"""Construct a separate run from a prepared lexical ranking and complete reranker scores.

No labels or earlier answers enter the reordered job file. The output can be run
using bench.full with FULL pointing at the candidate directory. With --reuse, saved
answers are kept for questions whose five pages and their order did not change,
because the reader would get exactly the same input. They are marked "reused".
"""

import argparse
import hashlib
import json
from pathlib import Path

from bench.data import OUT, WEIGHT, rows
from bench.full import PAGES, setup_of
from bench.rerank import chances
from engine.rerank import DEPTH, STAMP, SURE, blend
from engine.rerank import WEIGHT as BLEND_WEIGHT


def reorder(found, record):
    ranked = chances(found)
    if len(ranked) < 2 or ranked[0][1] >= SURE:
        return ranked
    expected = [pid for pid, _ in ranked[:DEPTH]]
    if (
        not record
        or record["stamp"] != STAMP
        or record["pages"] != expected
        or len(record["scores"]) != len(expected)
    ):
        raise ValueError("Missing, stale or misaligned reranker scores")
    return blend(ranked, record["scores"])


def prepare(source, dest):
    if dest.exists():
        raise FileExistsError("Use a fresh candidate directory")
    jobs = rows(source / "jobs.jsonl")
    scores = rows(source / "rerank.jsonl")
    by_id = {(r["set"], r["id"]): r for r in scores}
    if (
        len(by_id) != len(scores)
        or len({(r["set"], r["id"]) for r in jobs}) != len(jobs)
        or len(jobs) != sum(WEIGHT.values())
    ):
        raise ValueError("Incomplete run or repeated question")
    for j in jobs:
        j["found"] = reorder(j["found"], by_id.get((j["set"], j["id"])))
    dest.mkdir(parents=True)
    (dest / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (dest / "pages.jsonl").write_bytes((source / "pages.jsonl").read_bytes())
    info = {
        "stamp": STAMP,
        "weight": BLEND_WEIGHT,
        "threshold": SURE,
        "ranking_sha256": hashlib.sha256((dest / "jobs.jsonl").read_bytes()).hexdigest(),
    }
    (dest / "candidate.json").write_text(json.dumps(info, indent=2))


def reuse(source, dest):
    """Copy answers for unchanged reader inputs. Reads no reference answers."""
    before = {(j["set"], j["id"]): j for j in rows(source / "jobs.jsonl")}
    saved = {(r["set"], r["id"]): r for r in rows(source / "answers.jsonl")}
    if (dest / "answers.jsonl").exists() or any(r["setup"] != setup_of(source) for r in saved.values()):
        raise ValueError("Answers exist already, or come from another reader")
    if (source / "pages.jsonl").read_bytes() != (dest / "pages.jsonl").read_bytes():
        raise ValueError("Page text differs")
    setup, kept = setup_of(dest), []
    for j in rows(dest / "jobs.jsonl"):
        key = j["set"], j["id"]
        old = before[key]
        same = [i for i, _ in old["found"][:PAGES]] == [i for i, _ in j["found"][:PAGES]]
        if same and old["question"] == j["question"]:
            kept.append({**saved[key], "setup": setup, "reused": True})
    (dest / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    print("reused", len(kept), "to answer", len(before) - len(kept))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT / "full")
    parser.add_argument("--dest", type=Path, default=OUT / "candidate")
    parser.add_argument("--reuse", action="store_true", help="keep saved answers for unchanged inputs")
    args = parser.parse_args()
    prepare(args.source, args.dest)
    if args.reuse:
        reuse(args.source, args.dest)
