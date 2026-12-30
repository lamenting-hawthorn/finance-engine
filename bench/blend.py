"""Does the re-ranker improve page order when its score is added to the search score?

  python -m bench.blend rerank4b              fit the weight on tune questions
  python -m bench.blend rerank4b check 0.46   confirm that weight on check questions
"""

import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from bench.data import OUT, development, everything, half
from bench.rerank import chances, saved
from bench.search import SHARE, mrr
from engine.rerank import DEPTH, SURE


def main():
    name, side = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "tune"
    if side == "check" and len(sys.argv) < 4:
        raise SystemExit("give the weight fitted on tune: a check must not fit its own weight")
    scored, data, unsure = saved(name), {}, {}
    for key, whole in everything().items():
        top = json.loads((OUT / f"top-{key}.json").read_text())
        part = [q for q in development(whole) if half(q) == side]
        doubt = [q for q in part if len(top[q["id"]]) > 1 and chances(top[q["id"]])[0][1] < SURE]
        unsure[key] = len(doubt) / len(part)
        lex, rer, gold = [], [], []
        for q in doubt:
            found, have = top[q["id"]][:DEPTH], scored.get(q["id"], {})
            if any(i not in have for i, _ in found):
                continue
            ids, gap = [i for i, _ in found], [-np.inf] * (DEPTH - len(found))
            lex.append([x for _, x in found] + gap)
            rer.append([have[i] for i in ids] + [0] * len(gap))
            gold.append(ids.index(q["context_id"]) if q["context_id"] in ids else -1)
        data[key] = np.array(lex), np.array(rer), np.array(gold)

    def rank(key, a, only=False):
        lex, rer, gold = data[key]
        s = np.where(np.isfinite(lex), (0 if only else lex) + a * rer, -np.inf)
        own = s[np.arange(len(s)), gold][:, None]
        return np.where(gold >= 0, (s >= own).sum(1) - 1, 99)

    def loss(a, keys):
        total = 0
        for k in keys:
            lex, rer, gold = data[k]
            s = np.where(np.isfinite(lex), lex + a * rer, -1e9)
            p = s - s.max(1, keepdims=True)
            p -= np.log(np.exp(p).sum(1, keepdims=True))
            total -= p[np.arange(len(s)), gold][gold >= 0].mean()
        return total

    def best(keys):
        return minimize_scalar(lambda a: loss(a, keys), bounds=(0, 3), method="bounded").x

    a = float(sys.argv[3]) if len(sys.argv) > 3 else best(list(data))
    gain, spread = 0, 0
    print(f"weight {a:.3f}")
    for k, w in zip(data, SHARE):
        base, new = rank(k, 0), rank(k, a)
        diff = np.where(new < 3, 1 / (new + 1.0), 0) - np.where(base < 3, 1 / (base + 1.0), 0)
        w = w * unsure[k]
        gain, spread = gain + w * diff.mean(), spread + (w * diff.std() / len(diff) ** 0.5) ** 2
        others = f"  weight from other sets {mrr(rank(k, best([o for o in data if o != k]))):.1%}" if side == "tune" else ""
        print(f"{k:10} n={len(base)} unsure={unsure[k]:.0%}  search {mrr(base):.1%}  re-ranker alone {mrr(rank(k, 1, True)):.1%}  "
              f"both {mrr(new):.1%}{others}  top 3 {np.mean(base < 3):.1%} -> {np.mean(new < 3):.1%}  "
              f"top 5 {np.mean(base < 5):.1%} -> {np.mean(new < 5):.1%}")
    print(f"gain over all questions: {100 * gain:+.2f} points of MRR@3 (95% +/- {196 * spread ** 0.5:.2f})")


if __name__ == "__main__":
    main()
