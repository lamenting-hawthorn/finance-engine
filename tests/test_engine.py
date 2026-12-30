import json
import unittest

from bench.data import match
from engine.calc import evaluate, number
from engine.reader import _printed, answer, check


def reply(kind="number", inputs=(), expression="a", **k):
    items = [{"name": n, "value": v, "page": p, "where": ""} for n, v, p in inputs]
    return json.dumps({"kind": kind, "inputs": items, "expression": expression, "unit": "", "text": "", **k})


class Calc(unittest.TestCase):
    def test_numbers(self):
        for text, want in {"$ 1,234.5": 1234.5, "(20)": -20, "$ (1,000)": -1000, "2.7%": 2.7,
                           "—": 0, "$ -": 0, "-5": -5, ".5": 0.5, "-9 ( 9 )": -9, "$ -259 ( 259 )": -259,
                           "29% ( 29 % )": 29, "-$5": -5, "$(5)": -5, "non-GAAP 45": 45, "(2.1)%": -2.1}.items():
            self.assertEqual(number(text), want, text)
        for text in ("", "n/a", "10 to 12", "$ 1 234"):
            with self.assertRaises(ValueError):
                number(text)

    def test_expressions(self):
        n = {"a": 10, "b": 8, "c": 3}
        for text, want in {"(a-b)/b*100": 25, "avg(a,b)": 9, "avg([a,b])": 9, "count([a>5,b>9,c>1])": 2,
                           "argmax({2018:a,2019:b})": 2018, "argmin({2018:a,2019:b})": 2019,
                           "2019 if a<b else 2018": 2018, "a > b": True, "sum([a,b,c])": 21, "3": 3}.items():
            self.assertEqual(evaluate(text, n), want, text)

    def test_unsafe_or_bad(self):
        for text in ("__import__('os')", "a.real", "a/0", "9**9**9", "[a]", "zz", "'x'", "(-1)**0.5", "",
                     "argmax({2018:a,2018:b})", "(10**100)**4", "[1]*10**10", "((((10**100)**100)**100)**100)"):
            with self.assertRaises(ValueError, msg=text):
                evaluate(text, {"a": 1, "b": 2})


class Reader(unittest.TestCase):
    def test_printed_is_whole_figure(self):
        self.assertTrue(_printed("1,234", "| 1,234 |"))
        self.assertFalse(_printed("234", "| 1,234 |"))
        self.assertFalse(_printed("12", "| 12.5 |"))
        self.assertTrue(_printed("(20)", "loss of 20."))

    def test_grounding(self):
        r = check(reply(inputs=[("a", "50", 1)]), ["none", "value 50"])
        self.assertEqual((r["value"], r["grounded"], r["inputs"][0]["found"]), (50, True, 2))
        self.assertFalse(check(reply(inputs=[("a", "51", 1)]), ["value 50"])["grounded"])

    def test_odd_replies_are_retried(self):
        for raw in ("[]", "null", "{}", "x", reply(inputs=[("a", 5, 1)]), reply(expression=None), "[" * 9000):
            with self.assertRaises(ValueError, msg=raw[:40]):
                check(raw, ["5"])
        self.assertEqual(check(reply(inputs=[("a", "5", "1")]), ["5"])["value"], 5)

    def test_not_grounded(self):
        self.assertFalse(check(reply(inputs=[("a", "5", 1)], expression="987654"), ["5"])["grounded"])
        self.assertFalse(check(reply(expression="9"), ["5"])["grounded"])
        self.assertTrue(check(reply(inputs=[("a", "5.0", 1)], expression="a*1000"), ["5"])["grounded"])

    def test_retry_then_fail(self):
        replies = iter([reply(expression="zz"), reply(inputs=[("a", "50", 1)])])
        r = answer(lambda m: {"text": next(replies), "finish": "stop", "in": 1, "out": 1}, "q", [("t", "50")])
        self.assertEqual((r["value"], len(r["errors"]), r["usage"]["in"]), (50, 1, 2))
        cut = answer(lambda m: {"text": "", "finish": "length", "in": 1, "out": 1}, "q", [("t", "50")])
        self.assertEqual(cut["kind"], "failed")

    def test_metric(self):
        self.assertTrue(match(-25, 0.25) and match(True, 1) and match(False, 0) and match(99.5, 1))
        self.assertFalse(match(None, 1) or match(1.02, 1) or match(0, 1))


if __name__ == "__main__":
    unittest.main()
