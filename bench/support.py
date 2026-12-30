"""Audit evidence flags using development reader traces, without exporting any source text."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from bench.data import OUT, match, rows
from bench.paired import RESULT, collect, index
from engine.evidence import verify
from engine.search import Page

SCORES = RESULT.with_name("dev-support.jsonl")


def build(trace, questions, texts):
    ranks = index(rows(RESULT.with_name("dev-rankings.jsonl")), questions)
    scores = []
    with trace.open() as f:
        for raw in f:
            r = json.loads(raw)
            key = r["set"], r["id"]
            if key not in questions:
                continue
            pages = [Page(pid, texts[key[0], pid][1]) for pid, _ in ranks[key]["found"][:5]]
            evidence = verify(r, pages, questions[key]["question"])
            scores.append(
                {
                    "id": key[1],
                    "subset": key[0],
                    "score": evidence["score"],
                    "value": r["value"],
                    "flags": sorted({msg.split(": ")[-1] for msg in evidence["reasons"]}),
                }
            )
    index(scores, questions)
    return scores


def stricter(value, gold):
    if value is None:
        return False
    try:
        gold = float(gold)
    except (TypeError, ValueError):
        return False
    if abs(gold) < 0.01:
        return abs(value) < 0.01
    return any(math.isclose(value * k, gold, rel_tol=0.01) for k in (1, 100, 0.01))


def report(scores, questions):
    summary = defaultdict(Counter)
    for key, r in index(scores, questions).items():
        gold = questions[key]["program_answer"]
        level = (
            "no_numeric_answer" if r["value"] is None else ("all_checks_pass" if r["score"] == 100 else "review")
        )
        summary[level].update(n=1, number_match=match(r["value"], gold), signed_match=stricter(r["value"], gold))
    return {name: dict(counts) for name, counts in summary.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="reader answers.jsonl with input traces")
    args = parser.parse_args()
    qs, pages = collect()
    if args.build:
        saved = build(args.build, qs, pages)
        output = OUT / "support.jsonl"
        output.write_text("".join(json.dumps(x) + "\n" for x in saved))
    else:
        saved = rows(SCORES)
    print(json.dumps(report(saved, qs), indent=2))
