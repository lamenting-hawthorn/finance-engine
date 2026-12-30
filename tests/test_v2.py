import json
import unittest

from bench.financebench import coverage
from bench.submission import validate
from engine.ask import Engine
from engine.filings import FilingSearch
from engine.search import Page


class Verification(unittest.TestCase):
    def ask(self, text, value, unit="USD millions", expression="x", question="Revenue of Acme in 2019?"):
        def model(messages):
            response = {
                "kind": "number",
                "unit": unit,
                "expression": expression,
                "text": "",
                "inputs": [{"name": "x", "value": value, "where": "Revenue 2019", "page": 1}],
            }
            return dict(text=json.dumps(response), finish="stop", **{"in": 1, "out": 1})

        return Engine([Page("Acme.pdf, page 1", text, "Acme")], model).ask(question)

    def test_negative(self):
        page = "2019 in millions\n| Revenue | ($1,250) |"
        bad = self.ask(page, "1,250")
        self.assertFalse(bad["grounded"])
        self.assertIn("x: sign mismatch", bad["warnings"])
        good = self.ask(page, "(1,250)")
        self.assertEqual(good["evidence_support"]["score"], 100)
        self.assertEqual(good["inputs"][0]["evidence"]["line"], 2)

    def test_sign_after_calculation(self):
        page = "2019 in millions\n| Revenue | ($20) |"
        for formula in ("abs(x)", "-x", "x * -1"):
            r = self.ask(page, "($20)", expression=formula)
            self.assertIn("calculation reversed the source sign", r["warnings"])
            self.assertFalse(r["grounded"])
        self.assertTrue(self.ask(page, "($20)", expression="abs(x)", question="Absolute magnitude?")["grounded"])

    def test_scale_and_currency(self):
        page = "2019 in millions\n| Revenue | $100 |"
        self.assertIn("scale mismatch", self.ask(page, "100", "USD thousands")["warnings"])
        self.assertIn("currency mismatch", self.ask(page, "100", "EUR millions")["warnings"])
        self.assertIn(
            "requested scale differs from answer",
            self.ask(page, "100", question="Revenue in billions?")["warnings"],
        )
        self.assertTrue(self.ask(page, "100", "USD thousands", "x * 1000")["grounded"])
        self.assertFalse(self.ask(page, "100", "USD thousands", "x / 1000")["grounded"])

    def test_year_column(self):
        page = "in millions\n| Item | 2019 | 2018 |\n| Revenue | 22 | 18 |"
        self.assertTrue(self.ask(page, "22")["grounded"])
        self.assertIn("x: year column mismatch", self.ask(page, "18")["warnings"])

    def test_ambiguous_and_percent(self):
        self.assertFalse(self.ask("2019 Revenue 12 12", "12")["grounded"])
        self.assertFalse(self.ask("2019 Revenue 12%", "12")["grounded"])
        self.assertFalse(self.ask("2019 Revenue 12", "12%")["grounded"])


class Retrieval(unittest.TestCase):
    def test_expansion_respects_filing_and_budget(self):
        def page(doc, n, text):
            return Page(f"{doc}.pdf, page {n}", text, "Acme")

        anchor = page("a", 1, "Note 3 Revenue\n| Revenue | 40 |")
        other = page("b", 2, "Continued\n| Products | 10 |")
        extra = page("a", 2, "Continued\n| Services | 30 |")
        rest = [page("a", n, "Other business information") for n in (4, 5, 6, 7)]
        s = FilingSearch([anchor, other, extra] + rest)
        s.rank = lambda q, k: [(p, 0.1) for p in [anchor] + rest + [other, extra]]
        selected, reasons = s.retrieve("Revenue of Acme")
        self.assertEqual(len(selected), 5)
        self.assertEqual(selected[-1][0], extra)
        self.assertIn("continued table", reasons[extra.id])
        self.assertNotIn(other.id, reasons)

    def test_related_row(self):
        pages = [Page(f"a, page {n}", "| Revenue | 50 |" if n in (1, 8) else "Other") for n in range(1, 9)]
        s = FilingSearch(pages)
        s.rank = lambda q, k: [(p, 0.1) for p in pages]
        selected, reasons = s.retrieve("Revenue")
        self.assertIn("matching table row", reasons[pages[-1].id])
        self.assertEqual(len(selected), 5)


class Audit(unittest.TestCase):
    def test_candidate_guard(self):
        from bench.candidate import reorder
        from engine.rerank import STAMP

        found = [("a", 1), ("b", 1)]
        with self.assertRaises(ValueError):
            reorder(found, None)
        record = {"stamp": STAMP, "pages": ["a", "b"], "scores": [0, 3]}
        self.assertEqual(reorder(found, record)[0][0], "b")
        with self.assertRaises(ValueError):
            reorder(found, {**record, "pages": ["b", "a"]})

    def test_formats(self):
        row = {"id": "i", "subset": "s", "prediction": "", "context_id": "abc"}
        for x in ("abc", ["abc"], ["abc", "ab"]):
            self.assertEqual(validate(dict(row, context_id=x), "s", row, {"abc", "ab"})[0], "abc")
        for x in ("a", [], ["abc", "abc"], ["a", "b", "c", "d"]):
            with self.assertRaises(ValueError):
                validate(dict(row, context_id=x), "s", row, {"abc", "ab"})
        with self.assertRaises(ValueError):
            validate(dict(row, prediction="NaN"), "s", row, {"abc"})

    def test_evidence_denominators(self):
        q = {"doc_name": "a", "evidence": [{"evidence_page_num": 0}, {"evidence_page_num": 1}]}
        self.assertEqual(coverage(q, ["a.pdf, page 1, part 2"]), (True, False, True))
        self.assertEqual(coverage(q, ["a.pdf, page 1", "a.pdf, page 2"]), (True, True, True))
        self.assertEqual(coverage(dict(q, evidence=[]), []), (False, False, False))
