import unittest

from engine.rerank import DEPTH, SURE, Reranker, blend


class Order(unittest.TestCase):
    def test_blend_keeps_total_and_unscored_pages(self):
        found = [("a", 0.5), ("b", 0.3), ("c", 0.2)]
        new = blend(found, [0, 5])
        self.assertEqual([p for p, _ in new], ["b", "a", "c"])
        self.assertAlmostEqual(sum(c for _, c in new), 1)
        self.assertEqual(blend([], []), [])

    def test_model_is_asked_only_when_unsure(self):
        asked = []

        class Fake(Reranker):
            def scores(self, question, pages):
                asked.append(len(pages))
                return list(range(len(pages)))

        class Pages:
            def __init__(self, first):
                self.first = first

            def find(self, question, k):
                return [("p0", self.first)] + [(f"p{i}", (1 - self.first) / (k - 1)) for i in range(1, k)]

        model = Fake("http://x")
        self.assertEqual(model.find(Pages(SURE), "q", 3)[0][0], "p0")
        self.assertEqual(asked, [])
        self.assertEqual(len(model.find(Pages(0.2), "q", 3)), 3)
        self.assertEqual(asked, [DEPTH])


if __name__ == "__main__":
    unittest.main()
