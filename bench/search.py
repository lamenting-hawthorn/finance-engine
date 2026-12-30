"""Score page finding on development questions, and fit the search weights.

  python -m bench.search signals FinQA    save signals for the best 60 pages
  python -m bench.search fit              fit weights and report honest checks
  python -m bench.search export           save page order using the engine's weights
"""

import hashlib
import json
import sys

import numpy as np
from scipy.optimize import minimize

from bench.data import OUT, WEIGHT, development, everything, half, pages_of
from engine.search import WEIGHTS, Search

START = {"words": 1, "pairs": 0.6, "line": 0.4, "row_whole": 0.25, "row_part": 0.15, "cover": 0.6,
         "report_year": 0.4, "years_head": 0.2, "length": -0.08}
KEEP = 60
SHARE = np.array(list(WEIGHT.values())) / sum(WEIGHT.values())


def signals(name):
    whole = everything()[name]
    pages, questions = pages_of(whole), development(whole)
    where = {p.id: i for i, p in enumerate(pages)}
    search, kept, tops = Search(pages), [], []
    for i in range(0, len(questions), 300):
        parts, allowed = search.signals([q["question"] for q in questions[i : i + 300]])
        first = np.where(allowed, sum(w * parts[k] for k, w in START.items()), -np.inf)
        top = np.argsort(-first, axis=1, kind="stable")[:, :KEEP]
        ok = np.take_along_axis(allowed, top, 1)
        kept.append(np.stack([np.take_along_axis(np.asarray(v), top, 1) for v in parts.values()], 2).astype(np.float32))
        tops.append(np.where(ok, top, -1))
    np.savez(OUT / f"signals-{name}.npz", x=np.concatenate(kept), top=np.concatenate(tops), names=list(parts),
             gold=[where[q["context_id"]] for q in questions], tune=[half(q) == "tune" for q in questions],
             ids=[q["id"] for q in questions],
             group=[hashlib.sha256(q["company_name"].lower().encode()).digest()[0] % 2 for q in questions])


def ranks(d, w):
    """Rank of the right page, ties counted against us; 99 if it is not in the list."""
    s = np.where(d["ok"], d["x"] @ w, -np.inf)
    own = np.where(d["hit"], s, -np.inf).max(1, keepdims=True)
    return np.where(d["hit"].any(1), (s >= own).sum(1) - 1, 99)


def mrr(r):
    return np.where(r < 3, 1 / (r + 1), 0).mean()


def fit(parts, penalty=1e-4):
    """Softmax over the listed pages; each dataset counts the same."""
    parts = [(d["x"][m], d["ok"][m], d["hit"][m]) for d, m in parts]

    def loss(w):
        total, slope = 0, np.zeros(len(w))
        for x, ok, hit in parts:
            s = np.where(ok, x @ w, -1e9)
            p = np.exp(s - s.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            total -= np.log((p * hit).sum(1).clip(1e-9)).mean() / len(parts)
            slope += np.einsum("ij,ijk->k", p - hit, x) / len(x) / len(parts)
        return total + penalty * w @ w, slope + 2 * penalty * w

    return minimize(loss, np.zeros(parts[0][0].shape[2]), jac=True, method="L-BFGS-B", options={"maxiter": 80}).x


def show(label, r):
    m = [mrr(x) for x in r]
    r3 = [np.mean(x < 3) for x in r]
    print(f"{label:46}" + " ".join(f"{x:.1%}" for x in m) + f"  weighted {np.dot(m, SHARE):.1%}   top 3: "
          + " ".join(f"{x:.1%}" for x in r3) + f"  {np.dot(r3, SHARE):.1%}", flush=True)


def export():
    for name, whole in everything().items():
        d, ids = np.load(OUT / f"signals-{name}.npz"), [p.id for p in pages_of(whole)]
        s = np.where(d["top"] >= 0, d["x"] @ np.array([WEIGHTS[str(n)] for n in d["names"]]), -1e9)
        out = {}
        for q, top, row in zip(d["ids"], d["top"], s, strict=True):
            order = [i for i in np.argsort(-row, kind="stable")[:20] if top[i] >= 0]
            out[str(q)] = [[ids[top[i]], round(float(row[i]), 4)] for i in order]
        (OUT / f"top-{name}.json").write_text(json.dumps(out))


def report():
    data = []
    for name in WEIGHT:
        d = dict(np.load(OUT / f"signals-{name}.npz"))
        d["ok"], d["hit"] = d["top"] >= 0, d["top"] == d["gold"][:, None]
        d["use"] = d["hit"].any(1)
        data.append(d)
    names = [str(n) for n in data[0]["names"]]
    print(f"{'MRR@3':46}" + " ".join(WEIGHT))
    tuned = fit([(d, d["tune"] & d["use"]) for d in data])
    show("fitted on tune, scored on tune", [ranks(d, tuned)[d["tune"]] for d in data])
    show("fitted on tune, scored on check", [ranks(d, tuned)[~d["tune"]] for d in data])
    other = fit([(d, ~d["tune"] & d["use"]) for d in data])
    show("cross-fitted, all development questions", [np.where(d["tune"], ranks(d, other), ranks(d, tuned)) for d in data])
    alone = [fit([(o, o["tune"] & o["use"]) for o in data if o is not d]) for d in data]
    show("each dataset scored by weights from the others", [ranks(d, w)[~d["tune"]] for d, w in zip(data, alone)])
    sides = [fit([(d, d["use"] & (d["group"] != g)) for d in data]) for g in (0, 1)]
    show("companies held out", [np.where(d["group"] == 0, ranks(d, sides[0]), ranks(d, sides[1])) for d in data])
    print("weights:", {n: round(float(w), 2) for n, w in zip(names, tuned)})
    (OUT / "weights.json").write_text(json.dumps({n: round(float(w), 2) for n, w in zip(names, tuned)}))


if __name__ == "__main__":
    {"signals": lambda: signals(sys.argv[2]), "fit": report, "export": export}[sys.argv[1]]()
