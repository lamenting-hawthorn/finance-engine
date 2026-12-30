"""Ask an open re-ranker model to score the best pages for unsure questions.

  python -m bench.rerank run --name rerank4b --half tune --n 400 300 900
  python -m bench.rerank export --name rerank4b     page order with the scores blended in
"""

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from bench.data import (
    OUT,
    WEIGHT,
    development,
    everything,
    half,
    pages_of,
    rows,
    sample,
)
from engine.rerank import DEPTH, STAMP, SURE, Reranker, blend


def chances(found):
    """[[page id, search score]] to [(page id, chance)], as Search.find gives them."""
    parts = [math.exp(s - found[0][1]) for _, s in found]
    return [(i, p / sum(parts)) for (i, _), p in zip(found, parts)]


def saved(name):
    """{question id: {page id: score}}. Scores belong to pages, so a new page order can reuse them."""
    path, out = OUT / f"{name}.jsonl", {}
    for r in rows(path) if path.exists() else ():
        if r["stamp"] != STAMP:
            raise SystemExit(f"{path.name} was made with another prompt; use a new --name")
        out.setdefault(r["id"], {}).update(zip(r["pages"], r["scores"], strict=True))
    return out


def run(a):
    model, have, jobs = Reranker(a.url), saved(a.name), []
    for (name, whole), n in zip(everything().items(), a.n, strict=True):
        page, questions = {p.id: p for p in pages_of(whole)}, development(whole)
        top = json.loads((OUT / f"top-{name}.json").read_text())
        pool = sorted((q for q in questions if half(q) == a.half and chances(top[q["id"]])[0][1] < SURE), key=lambda q: q["id"])
        random.Random(5).shuffle(pool)
        # First the questions the reader test uses, then those scored before.
        reader = {q["id"] for q in sample(questions, a.half)}
        pool.sort(key=lambda q: (q["id"] not in reader, q["id"] not in have))
        need = [(q, [page[i] for i, _ in top[q["id"]][:DEPTH] if i not in have.get(q["id"], ())]) for q in pool[:n]]
        jobs += [(name, q, pages) for q, pages in need if pages]
        print(name, "unsure:", len(pool), "taken:", len(need), "pages to score:", sum(len(p) for _, p in need))

    def one(job):
        name, q, pages = job
        return {"id": q["id"], "set": name, "pages": [p.id for p in pages],
                "scores": model.scores(q["question"], pages), "stamp": STAMP}

    start = time.time()
    with (OUT / f"{a.name}.jsonl").open("a") as f, ThreadPoolExecutor(a.workers) as pool:
        for i, future in enumerate(as_completed([pool.submit(one, j) for j in jobs]), 1):
            f.write(json.dumps(future.result()) + "\n")
            f.flush()
            if i % 200 == 0:
                print(i, f"{i / (time.time() - start):.1f} questions/s", flush=True)
    print(f"{len(jobs)} questions in {time.time() - start:.0f}s")


def export(a):
    """Write blended-<SET>.json for bench.t2 --order blended. Questions without scores are left out."""
    have = saved(a.name)
    for name in WEIGHT:
        top, out, missing = json.loads((OUT / f"top-{name}.json").read_text()), {}, 0
        for q, found in top.items():
            found = chances(found)
            if len(found) > 1 and found[0][1] < SURE:
                scores = [have.get(q, {}).get(i) for i, _ in found[:DEPTH]]
                if None in scores:
                    missing += 1
                    continue
                found = blend(found, scores)
            out[q] = found
        (OUT / f"blended-{name}.json").write_text(json.dumps(out))
        print(name, len(out), "ordered,", missing, "left out because they have no scores yet")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("do", choices=["run", "export"])
    p.add_argument("--url", default="http://127.0.0.1:8001")
    p.add_argument("--half", default="tune", choices=["tune", "check"])
    p.add_argument("--n", type=int, nargs=3, default=[400, 300, 900])
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    {"run": run, "export": export}[a.do](a)
