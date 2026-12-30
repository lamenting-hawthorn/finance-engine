"""T2-RAGBench score on a sample of development questions, for trying changes.

  python -m bench.search signals FinQA    (and ConvFinQA, TAT-DQA), then:
  python -m bench.search export
  python -m bench.t2 --name try1

Test questions are never scored here. Their pages are part of the collection.
"""

import argparse
import collections
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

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


def report(results, label):
    print(f"--- {label}")
    total = 0
    for name, weight in WEIGHT.items():
        r = [x for x in results if x["set"] == name]
        if not r:
            continue
        nm = sum(x["ok"] for x in r) / len(r)
        hit = [x for x in r if x["hit"]]
        total += nm * weight / sum(WEIGHT.values())
        print(f"{name:10} n={len(r)} NM={nm:.1%} right-page NM={sum(x['ok'] for x in hit) / max(1, len(hit)):.1%} "
              f"(n={len(hit)})")
    n = len(results)
    out = sorted(x["usage"]["out"] for x in results)
    print(f"weighted NM={total:.1%}  grounded={sum(x['grounded'] for x in results) / n:.1%}  "
          f"tokens/q in={sum(x['usage']['in'] for x in results) / n:.0f} out={sum(out) / n:.0f} "
          f"p95 out={out[int(n * 0.95)]}")
    print("wrong by kind:", dict(collections.Counter(x["kind"] for x in results if not x["ok"])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="inkling")
    p.add_argument("--effort", default="low")
    p.add_argument("--n", type=int, default=100, choices=range(1, 301), metavar="1-300", help="questions per dataset")
    p.add_argument("--half", default="tune", choices=["tune", "check"])
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--pages", type=int, default=5, help="pages shown to the reader")
    p.add_argument("--order", default="top", choices=["top", "blended"], help="page order: search, or with the re-ranker")
    p.add_argument("--name", required=True)
    a = p.parse_args()
    model = Model(a.url, a.model, a.effort)
    jobs = []
    for name, whole in everything().items():
        pages = {p.id: (f"{p.company}, {p.year} report", p.text) for p in pages_of(whole)}
        saved = json.loads((OUT / f"{a.order}-{name}.json").read_text())
        for q in sample(development(whole), a.half)[: a.n]:
            ids = [page for page, _ in saved[q["id"]]][: a.pages]
            jobs.append((name, q, [pages[i] for i in ids], ids))
    random.Random(1).shuffle(jobs)

    def run(job):
        name, q, pages, ids = job
        start = time.time()
        try:
            r = answer(model, q["question"], pages)
        except Exception as exc:  # noqa: BLE001 - a dead server must not look like a wrong answer
            return {"id": q["id"], "crash": repr(exc)[:200]}
        gold = q["program_answer"]
        return {"id": q["id"], "set": name, "question": q["question"], "gold": gold, **r,
                "ok": match(r["value"], gold),
                "hit": q["context_id"] in ids, "pages": ids, "seconds": time.time() - start, "setup": setup}

    # Save each answer as it arrives, so a stopped run carries on where it was.
    # The stamp covers what decides an answer: the reader's code and the pages shown.
    code = "".join((OUT.parent / "engine" / f).read_text() for f in ("reader.py", "calc.py"))
    shown = sorted((name, q["id"], ids, pages) for name, q, pages, ids in jobs)
    setup = hashlib.sha256(f"{a.model} {a.effort} {shown} {code}".encode()).hexdigest()[:12]
    path = OUT / f"{a.name}.jsonl"
    if path.exists() and any(r["setup"] != setup for r in rows(path)):
        raise SystemExit(f"{path.name} was made with another setup; use a new --name")
    done = {r["id"]: r for r in rows(path)} if path.exists() else {}
    todo = [j for j in jobs if j[1]["id"] not in done]
    crashed, start = [], time.time()
    with path.open("a") as f, ThreadPoolExecutor(a.workers) as pool:
        for future in as_completed([pool.submit(run, j) for j in todo]):
            r = future.result()
            if "crash" in r:
                crashed.append(r)
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[r["id"]] = r
    wall = time.time() - start
    results = [done[j[1]["id"]] for j in jobs if j[1]["id"] in done]
    if crashed:
        raise SystemExit(f"{len(crashed)}/{len(todo)} requests crashed: {crashed[0]['crash']}")
    report(results, f"{a.name} effort={a.effort} half={a.half}")
    if todo:
        rate = len(todo) / wall
        print(f"wall={wall:.0f}s for {len(todo)}  {rate:.2f} q/s  full 23,088 = {23088 / rate / 3600:.1f} h")


if __name__ == "__main__":
    main()
