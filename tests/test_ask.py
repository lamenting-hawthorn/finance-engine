import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engine import __main__ as command
from engine import pdf
from engine.ask import LONGEST, Engine, load, show


def make_pdf(*pages, turn=0):
    """A small PDF. Each page is a list of (x, y, text). turn: quarters clockwise."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for texts in pages:
        matrix = ["1 0 0 1 {x} {y}", "0 -1 1 0 {y} {left}", "-1 0 0 -1 {left} {down}", "0 1 -1 0 {down} {x}"][turn]
        safe = [(x, y, t.replace("(", r"\(").replace(")", r"\)")) for x, y, t in texts]
        stream = "BT /F1 10 Tf " + " ".join(f"{matrix.format(x=x, y=y, left=600 - x, down=600 - y)} Tm ({t}) Tj" for x, y, t in safe) + " ET"
        kids.append(f"{len(objects) + 1} 0 R")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 600] /Contents {len(objects) + 2} 0 R "
                       "/Resources << /Font << /F1 3 0 R >> >> >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, at = "%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        at.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(at) + 1}\n0000000000 65535 f \n" + "".join(f"{a:010} 00000 n \n" for a in at)
    return (out + f"trailer << /Size {len(at) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF").encode()


TABLE = [(50, 500, "Year ended December 31, in millions"), (300, 480, "2019"), (400, 480, "2018"),
         (50, 460, "Total revenue . . . . . . . ."), (290, 460, "$"), (300, 460, "1,250"), (390, 460, "$"), (400, 460, "1,100"),
         (50, 440, "Net loss"), (296, 440, "(20"), (311, 440, ")"), (400, 440, "-")]


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def add(self, name, content):
        (self.folder / name).write_bytes(content if isinstance(content, bytes) else content.encode())


class Files(Folder):
    def test_table_rows(self):
        for turn in range(4):
            self.add("a.pdf", make_pdf(TABLE, turn=turn))
            self.assertEqual(pdf.read(self.folder / "a.pdf")[0].splitlines(), [
                "Year ended December 31, in millions", "|  | 2019 | 2018 |",
                "| Total revenue | $ 1,250 | $ 1,100 |", "| Net loss | (20) | - |"], turn)

    def test_two_columns_of_prose_are_not_mixed(self):
        left = [(50, 500 - 12 * i, f"left line {i}") for i in range(3)]
        right = [(320, 500 - 12 * i, f"right line {i}") for i in range(3)]
        self.add("a.pdf", make_pdf(left + right))
        self.assertEqual(pdf.read(self.folder / "a.pdf")[0].splitlines(), [t for *_, t in left + right])

    def test_labels_and_bad_files(self):
        self.add("Acme Tools_2019_10K.pdf", make_pdf(TABLE, [(50, 500, "second page")]))
        self.add("other.txt", "Water rights were sold.\fPage two.")
        self.add("broken_2020.pdf", b"not a pdf")
        self.add("scan_2018.pdf", make_pdf([]))
        self.add("notes.xlsx", b"ignored")
        for _ in range(2):  # the second time from the cache
            pages, notes = load(self.folder)
            self.assertEqual([(p.id, p.company, p.year) for p in pages], [
                ("Acme Tools_2019_10K.pdf, page 1", "Acme Tools", "2019"), ("Acme Tools_2019_10K.pdf, page 2", "Acme Tools", "2019"),
                ("other.txt, page 1", "", ""), ("other.txt, page 2", "", "")])
            self.assertEqual(len(notes), 3, notes)
        self.add("labels.csv", "file,company,year,symbol\nother.txt,Nevada Water Co,2021,NWC\n")
        self.assertEqual(load(self.folder)[0][2].title, "Nevada Water Co (NWC), 2021 report")

    def test_long_pages_are_split_without_loss(self):
        text = "\n".join(f"line {i} of a long page" for i in range(1000)) + "x" * LONGEST
        self.add("long_2019.txt", text)
        pages, _ = load(self.folder)
        self.assertEqual("".join(p.text for p in pages), text)
        self.assertTrue(all(len(p.text) <= LONGEST for p in pages))
        self.assertEqual(pages[1].id, "long_2019.txt, page 1, part 2")


class Ask(Folder):
    def reply(self, **change):
        whole = {"kind": "number", "inputs": [{"name": "a", "value": "1,250", "page": 1, "where": "Total revenue, 2019"}],
                 "expression": "a", "unit": "USD millions", "text": "", **change}
        return lambda messages: {"text": json.dumps(whole), "finish": "stop", "in": 1, "out": 1}

    def ask(self, question="Total revenue of Acme Tools in 2019?", **change):
        self.add("Acme Tools_2019_10K.pdf", make_pdf(TABLE))
        return Engine(load(self.folder)[0], self.reply(**change)).ask(question)

    def test_answer_names_its_page(self):
        r = self.ask()
        self.assertEqual((r["value"], r["warnings"], r["companies"]), (1250, [], ["Acme Tools"]))
        self.assertIn("Answer: 1,250 USD millions", show(r))
        self.assertIn("Acme Tools_2019_10K.pdf, page 1", show(r))

    def test_warnings(self):
        self.assertIn("Check before use", show(self.ask(expression="a*987")))
        self.assertIn("No known company", show(self.ask("Total revenue in 2019?")))
        self.assertIn("not found", show(self.ask(kind="not_found", inputs=[], expression="")))
        self.assertIn("Answer: It fell.\n", show(self.ask(kind="text", inputs=[], expression="", text="It fell.")))
        self.assertIn("Answer: no\n", show(self.ask(kind="yes_no", expression="a > 2000")))
        wrong = self.ask(inputs=[{"name": "a", "value": "77", "page": 1, "where": ""}])
        self.assertIn("NOT FOUND ON THE PAGES", show(wrong))

    def test_command(self):
        def run(*args):
            out = io.StringIO()
            with mock.patch("sys.argv", ["engine", *args]), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                command.main()
            return out.getvalue()

        self.add("Acme Tools_2019_10K.pdf", make_pdf(TABLE))
        with mock.patch.object(command, "Model", lambda url, name: self.reply()):
            self.assertIn("Answer: 1,250", run("Acme Tools revenue 2019", str(self.folder)))
            self.assertEqual(json.loads(run("Acme Tools revenue 2019", str(self.folder), "--json"))["value"], 1250)
        with self.assertRaisesRegex(SystemExit, "does not answer"):
            run("Acme Tools revenue 2019", str(self.folder), "--url", "http://127.0.0.1:9")
        with self.assertRaisesRegex(SystemExit, "Cannot open"):
            run("q", str(self.folder / "missing"))


if __name__ == "__main__":
    unittest.main()
