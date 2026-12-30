"""The two studies in the paper that need no GPU. Both write to results/analysis.json.

  python -m bench.analysis search    what each search signal adds (needs bench.search signals for all three sets)
  python -m bench.analysis errors    where a finished full run loses answers (set FULL as for bench.full)

Neither changes the engine. The search study fits and scores on development questions only.
"""

import ast
import json
import sys
from collections import defaultdict

import numpy as np

from bench.data import OUT, WEIGHT, everything, match, rows
from bench.full import FULL
from bench.search import SHARE, fit, mrr, ranks

RESULTS = OUT.parent / "results" / "analysis.json"
YEARS = ["report_year", "years_head", "years_text", "last_year+0", "last_year+1", "last_year+2"]
GROUPS = {"words": ["words"], "pairs": ["pairs"], "line": ["line"], "row names": ["row_part", "row_whole"],
          "cover": ["cover"], "years": YEARS, "length": ["length"]}


def search():
    """Fit on one half of the development pages, score the other half, with some signals left out."""
    data = []
    for name in WEIGHT:
        d = dict(np.load(OUT / f"signals-{name}.npz"))
        d["ok"], d["hit"] = d["top"] >= 0, d["top"] == d["gold"][:, None]
        d["use"] = d["hit"].any(1)
        data.append(d)
    names = [str(n) for n in data[0]["names"]]

    def score(keep, others=False):
        at = [names.index(n) for n in keep]
        part = [{**d, "x": d["x"][:, :, at]} for d in data]
        out = []
        for d in part:
            used = [o for o in part if o is not d] if others else part
            out.append(ranks(d, fit([(o, o["tune"] & o["use"]) for o in used]))[~d["tune"]])
        each = [mrr(r) for r in out]
        top = [np.mean(r < 5) for r in out]
        return {**{n: round(100 * m, 1) for n, m in zip(WEIGHT, each)},
                "MRR@3": round(100 * float(np.dot(each, SHARE)), 1), "top 5": round(100 * float(np.dot(top, SHARE)), 1)}

    table = {"all signals": score(names), "weights from the other two sets": score(names, others=True)}
    for label, group in GROUPS.items():
        table[f"without {label}"] = score([n for n in names if n not in group])
    table["only words"] = score(["words"])
    table["only words and years"] = score(["words", *YEARS])
    return {"questions": sum(int((~d["tune"]).sum()) for d in data), "table": table}


def errors():
    """Number Match by page rank, by kind of answer and by number of operations in the formula."""
    said = {(r["set"], r["id"]): r for r in rows(FULL / "answers.jsonl")}
    found = {(j["set"], j["id"]): [i for i, _ in j["found"]] for j in rows(FULL / "jobs.jsonl")}
    count = defaultdict(lambda: [0, 0])
    for name, questions in everything().items():
        for _, q in questions:
            r, order = said[name, q["id"]], found[name, q["id"]]
            ok = match(r["value"], q["program_answer"])
            rank = order.index(q["context_id"]) + 1 if q["context_id"] in order else 99
            keys = [("page rank", str(rank) if rank <= 5 else "not shown"), ("kind", r["kind"]),
                    ("set", name), ("page shown", name if rank <= 5 else "not shown")]
            if r["value"] is not None:
                tree = ast.walk(ast.parse(r["expression"].strip(), mode="eval"))
                steps = sum(isinstance(n, ast.BinOp | ast.Call) for n in tree)
                keys.append(("operations", str(steps) if steps < 2 else "2-3" if steps < 4 else "4 or more"))
            elif rank <= 5:
                keys.append(("no number", "page shown"))
            for key in keys:
                count[key][0] += 1
                count[key][1] += ok
    out = defaultdict(dict)
    for (group, label), (n, right) in sorted(count.items()):
        out[group][label] = {"questions": n, "matches": right, "share": round(100 * right / n, 1)}
    return dict(out)


if __name__ == "__main__":
    steps = {"search": search, "errors": errors}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    saved = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    saved[sys.argv[1]] = steps[sys.argv[1]]()
    RESULTS.write_text(json.dumps(saved, indent=1) + "\n")
    print(json.dumps(saved[sys.argv[1]], indent=1))
