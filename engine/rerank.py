"""Let an open re-ranker model settle the page order when search is unsure.

Any server with vLLM's /classify endpoint works. Tested with Qwen3-Reranker-4B.
"""

import hashlib
import json
import math
import urllib.request

TASK = ("Find the filing page whose table or text contains the exact figures needed to answer the question. "
        "Company, line item, period and filing year must match.")
PROMPT = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    "<Instruct>: {task}\n<Query>: {question}\n<Document>: {page}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
LONGEST = 20000  # characters of a page the model sees
DEPTH = 10  # pages to score
SURE = 0.9  # keep the search order above this chance
WEIGHT = 0.46  # fitted by bench/blend.py on development questions
STAMP = hashlib.sha256(f"{TASK}{PROMPT}{LONGEST}".encode()).hexdigest()[:12]


def blend(found, scores, weight=WEIGHT):
    """New order for [(page, chance)] when scores holds the model's score of the first pages.

    Pages without a score stay behind the scored ones, whatever their chance.
    """
    first, rest = found[: len(scores)], found[len(scores) :]
    if not first:
        return list(found)
    total = [math.log(max(c, 1e-12)) + weight * s for (_, c), s in zip(first, scores, strict=True)]
    parts = [math.exp(t - max(total)) for t in total]
    share = sum(c for _, c in first) / sum(parts)
    return sorted(((p, x * share) for (p, _), x in zip(first, parts)), key=lambda f: -f[1]) + rest


class Reranker:
    def __init__(self, url, model="rerank", timeout=300):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout

    def scores(self, question, pages):
        """One number per page: how much the model prefers "yes" to "no"."""
        texts = [f"{p.title}\n{p.text}"[:LONGEST] for p in pages]
        body = {"model": self.model, "use_activation": False,
                "input": [PROMPT.format(task=TASK, question=question, page=t) for t in texts]}
        request = urllib.request.Request(
            self.url + "/classify", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            reply = json.load(response)
        return [d["probs"][0] for d in sorted(reply["data"], key=lambda d: d["index"])]

    def order(self, question, found):
        """found: at least DEPTH pages from Search.find. Asks the model only when search is unsure."""
        if len(found) < 2 or found[0][1] >= SURE:
            return found
        return blend(found, self.scores(question, [p for p, _ in found[:DEPTH]]))

    def find(self, search, question, k=5):
        """Search.find with the re-ranker behind it."""
        return self.order(question, search.find(question, max(k, DEPTH)))[:k]
