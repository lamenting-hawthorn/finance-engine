"""Compare five-page reader outputs on the fixed check half of development filings."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bench.candidate import reorder
from bench.data import (
    OUT,
    WEIGHT,
    development,
    everything,
    match,
    pages_of,
    rows,
    sample,
)
from engine.reader import Model, answer

RESULT = OUT.parent / "results/dev-paired.jsonl"


def collect():
    questions, texts = {}, {}
    for name, whole in everything().items():
        for q in sample(development(whole), "check"):
            questions[name, q["id"]] = q
        for p in pages_of(whole):
            texts[name, p.id] = (f"{p.company}, {p.year} report", p.text)
    return questions, texts


def index(records, questions):
    by_key = {(r["subset"], r["id"]): r for r in records}
    if len(by_key) != len(records) or by_key.keys() != questions.keys():
        raise ValueError("Expected exactly the predetermined development sample")
    return by_key


def report(records, questions):
    pairs = index(records, questions)
    rankings = index(rows(RESULT.with_name("dev-rankings.jsonl")), questions)
    changed = 0
    for key, record in rankings.items():
        original = [i for i, _ in record["found"][:5]]
        reranked = [i for i, _ in reorder(record["found"], record["scores"])[:5]]
        if original != pairs[key]["original_pages"] or reranked != pairs[key]["reranked_pages"]:
            raise ValueError("Reader pages differ from replayed retrieval")
        if original == reranked and pairs[key]["baseline"] != pairs[key]["reranked"]:
            raise ValueError("Identical inputs must reuse one output")
        changed += original != reranked
    print("Changed page orders", changed, "of", len(pairs))
    total = [0, 0]
    for name, weight in WEIGHT.items():
        scores = []
        for key, r in pairs.items():
            if key[0] != name:
                continue
            gold = questions[key]["program_answer"]
            for field in ("baseline", "reranked"):
                if r[field] is not None and not math.isfinite(float(r[field])):
                    raise ValueError("Invalid prediction")
            scores.append(tuple(match(r[f], gold) for f in ("baseline", "reranked")))
        counts = [sum(x) for x in zip(*scores)]
        print(name, len(scores), counts, "wins/losses", scores.count((False, True)), scores.count((True, False)))
        for i, count in enumerate(counts):
            total[i] += weight * count / len(scores) / sum(WEIGHT.values())
    print("Weighted Number Match", *(f"{x:.2%}" for x in total))


def run(args, questions, texts):
    model = Model(args.url, "inkling")
    pairs = index(rows(RESULT if not args.resume else args.resume), questions)
    path = OUT / ("paired-resume.jsonl" if args.resume else "paired-output.jsonl")
    done = {}
    if path.exists():
        for r in rows(path):
            key = r["subset"], r["id"]
            if any(r[k] != pairs[key][k] for k in ("original_pages", "reranked_pages")):
                raise ValueError("Different input pages in checkpoint")
            done[key] = r

    def read(key):
        name, _ = key
        r = pairs[key].copy()
        for field, pages in (("baseline", "original_pages"), ("reranked", "reranked_pages")):
            if args.resume and r[field] != "missing":
                continue
            if field == "reranked" and r[pages] == r["original_pages"]:
                r[field] = r["baseline"]
                continue
            shown = [texts[name, pid] for pid in r[pages]]
            r[field] = answer(model, questions[key]["question"], shown)["value"]
        return r

    with path.open("a") as f, ThreadPoolExecutor(32) as pool:
        for future in as_completed([pool.submit(read, k) for k in pairs if k not in done]):
            r = future.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
    report(rows(path), questions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--resume", type=Path, help="partial pairs with missing values explicitly marked")
    args = parser.parse_args()
    questions, texts = collect()
    if args.run:
        run(args, questions, texts)
    else:
        report(rows(RESULT), questions)
