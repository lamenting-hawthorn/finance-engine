"""The complete T2-RAGBench, 23,088 questions, with the frozen engine.

python -m bench.full prepare   order pages for every question, write full/jobs.jsonl and full/pages.jsonl
python -m bench.full run       answer them with the model server (sees no reference answers)
python -m bench.full rerank    optional: score the first pages of unsure questions with the re-ranker
python -m bench.full report    score full/answers.jsonl against the references
python -m bench.full pack      write the leaderboard file, then read it back and score it
python -m bench.full check     score the published predictions in results/ (or another folder or ZIP), no GPU needed
"""

import collections
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from bench.data import OUT, WEIGHT, everything, match, pages_of, rows
from bench.rerank import chances
from bench.submission import check, export
from engine.reader import Model, answer
from engine.rerank import DEPTH, STAMP, SURE, Reranker, blend

FULL = Path(os.environ.get("FULL", OUT / "full"))
PAGES, WORKERS, TRIES = 5, 72, 3


def prepare():
    if (FULL / "candidate.json").exists():
        raise ValueError("Cannot overwrite a candidate ranking")
    import numpy as np

    from engine.search import Search

    FULL.mkdir(parents=True, exist_ok=True)
    jobs, used = [], {}
    for name, questions in everything().items():
        pages = pages_of(questions)
        search = Search(pages)
        for i in range(0, len(questions), 300):
            part = questions[i : i + 300]
            for (split, q), s in zip(part, search.scores([q["question"] for _, q in part]), strict=True):
                order = [int(k) for k in np.argsort(-s, kind="stable")[:20] if np.isfinite(s[k])]
                jobs.append(
                    {
                        "id": q["id"],
                        "set": name,
                        "split": split,
                        "question": q["question"],
                        "found": [[pages[k].id, round(float(s[k]), 4)] for k in order],
                    }
                )
        for p in pages:
            used[f"{name}/{p.id}"] = {
                "key": f"{name}/{p.id}",
                "title": f"{p.company}, {p.year} report",
                "full_title": p.title,
                "text": p.text,
            }
        print(name, len(questions), flush=True)
    if not len({(j["set"], j["id"]) for j in jobs}) == len(jobs) == 23088:
        raise SystemExit("some questions are missing or repeated")
    random.Random(1).shuffle(jobs)
    (FULL / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (FULL / "pages.jsonl").write_text("".join(json.dumps(p) + "\n" for p in used.values()))


def setup_of(folder):
    """A short stamp of the reader settings, its code and, for a candidate, its page ranking."""
    code = "".join((Path(__file__).parent.parent / "engine" / f).read_text() for f in ("reader.py", "calc.py"))
    setup = hashlib.sha256(f"inkling low {PAGES} {code}".encode()).hexdigest()[:12]
    if (folder / "candidate.json").exists():
        digest = hashlib.sha256((folder / "jobs.jsonl").read_bytes()).hexdigest()
        if digest != json.loads((folder / "candidate.json").read_text())["ranking_sha256"]:
            raise ValueError("Candidate ranking changed")
        setup = hashlib.sha256((setup + digest).encode()).hexdigest()[:12]
    return setup


def run(url="http://127.0.0.1:8000"):
    text = {p["key"]: (p["title"], p["text"]) for p in rows(FULL / "pages.jsonl")}
    setup = setup_of(FULL)
    path, model = FULL / "answers.jsonl", Model(url, "inkling", "low")
    done = rows(path) if path.exists() else []
    if any(r["setup"] != setup for r in done):
        raise SystemExit("answers.jsonl was made with another setup")
    done = {(r["set"], r["id"]) for r in done}
    todo = [j for j in rows(FULL / "jobs.jsonl") if (j["set"], j["id"]) not in done]

    def one(j):
        pages = [text[f"{j['set']}/{i}"] for i, _ in j["found"][:PAGES]]
        start = time.time()
        for attempt in range(TRIES):
            try:
                r = answer(model, j["question"], pages)
                break
            except Exception as exc:  # noqa: BLE001 - saved as a crash and counted as wrong
                r = {"value": None, "kind": "crash", "error": repr(exc)[:200]}
                time.sleep(2)
        return {"id": j["id"], "set": j["set"], **r, "seconds": round(time.time() - start, 1), "setup": setup}

    start, crashes = time.time(), 0
    with path.open("a") as f, ThreadPoolExecutor(WORKERS) as pool:
        for n, future in enumerate(as_completed([pool.submit(one, j) for j in todo]), 1):
            r = future.result()
            # A few failed requests count as wrong; many in a row mean the server is gone.
            crashes = crashes + 1 if r["kind"] == "crash" else 0
            if crashes >= 10:
                print("STOPPED: server not answering", flush=True)
                os._exit(1)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 200 == 0 or n == len(todo):
                rate = n / (time.time() - start)
                print(
                    f"{len(done) + n}/{len(done) + len(todo)} {rate:.2f} q/s, {(len(todo) - n) / rate / 3600:.1f} h left",
                    flush=True,
                )
    print("DONE", flush=True)


def rerank(url="http://127.0.0.1:8001"):
    if (FULL / "candidate.json").exists():
        raise ValueError("Already reranked")
    pages = {p["key"]: SimpleNamespace(title=p["full_title"], text=p["text"]) for p in rows(FULL / "pages.jsonl")}
    path, model = FULL / "rerank.jsonl", Reranker(url)
    done = {(r["set"], r["id"]) for r in rows(path)} if path.exists() else set()
    todo = [
        j
        for j in rows(FULL / "jobs.jsonl")
        if len(j["found"]) > 1 and chances(j["found"])[0][1] < SURE and (j["set"], j["id"]) not in done
    ]

    def one(j):
        ids = [i for i, _ in j["found"][:DEPTH]]
        for attempt in range(TRIES):
            try:
                scores = model.scores(j["question"], [pages[f"{j['set']}/{i}"] for i in ids])
                return {"id": j["id"], "set": j["set"], "pages": ids, "scores": scores, "stamp": STAMP}
            except OSError:
                time.sleep(3)
        raise SystemExit("re-ranker not answering")

    start = time.time()
    with path.open("a") as f, ThreadPoolExecutor(24) as pool:
        for n, future in enumerate(as_completed([pool.submit(one, j) for j in todo]), 1):
            f.write(json.dumps(future.result()) + "\n")
            f.flush()
            if n % 500 == 0 or n == len(todo):
                print(f"re-ranked {n}/{len(todo)} {n / (time.time() - start):.2f} q/s", flush=True)
    print("RERANK DONE", flush=True)


def report():
    found = {(j["set"], j["id"]): j for j in rows(FULL / "jobs.jsonl")}
    said = {(r["set"], r["id"]): r for r in rows(FULL / "answers.jsonl")}
    extra = (
        {(r["set"], r["id"]): r for r in rows(FULL / "rerank.jsonl")} if (FULL / "rerank.jsonl").exists() else {}
    )
    table = collections.defaultdict(list)
    for name, questions in everything().items():
        for split, q in questions:
            key = (name, q["id"])
            if key not in said:
                continue
            ids = [i for i, _ in found[key]["found"]]
            rank = ids.index(q["context_id"]) if q["context_id"] in ids else 99
            order = (
                [i for i, _ in blend(chances(found[key]["found"]), extra[key]["scores"])] if key in extra else ids
            )
            second = order.index(q["context_id"]) if q["context_id"] in order else 99
            row = (
                match(said[key]["value"], q["program_answer"]),
                1 / (rank + 1) if rank < 3 else 0,
                rank < PAGES,
                1 / (second + 1) if second < 3 else 0,
            )
            table[name, "all"].append(row)
            table[name, "test" if split == "test" else "development"].append(row)

    def mean(key, i):
        return sum(r[i] for r in table[key]) / len(table[key])

    print(
        f"answered {len(said)} of 23088, re-ranked {len(extra)}, crashed {sum(r['kind'] == 'crash' for r in said.values())}"
    )
    for key in sorted(table):
        print(
            f"{key[0]:10} {key[1]:12} n={len(table[key]):6} NM={mean(key, 0):.2%} MRR@3={mean(key, 1):.2%} right page shown={mean(key, 2):.2%} "
            f"MRR@3 with re-ranker={mean(key, 3):.2%}"
        )
    if all((n, "all") in table for n in WEIGHT):
        for i, label in ((0, "NM"), (1, "MRR@3"), (3, "MRR@3 with re-ranker")):
            print(
                f"weighted {label} = {sum(w * mean((n, 'all'), i) for n, w in WEIGHT.items()) / sum(WEIGHT.values()):.2%}"
            )


def pack():
    """One JSON line per question, as the organisers ask: id, subset, context_id (three pages) and prediction."""
    found = {(j["set"], j["id"]): [i for i, _ in j["found"][:3]] for j in rows(FULL / "jobs.jsonl")}
    said = {(r["set"], r["id"]): r["value"] for r in rows(FULL / "answers.jsonl")}
    dest = FULL / "ranked"
    dest.mkdir(exist_ok=True)
    for name, part in everything().items():
        lines = []
        for _, q in part:
            value = said[name, q["id"]]
            lines.append(
                json.dumps(
                    {
                        "id": q["id"],
                        "subset": name,
                        "context_id": found[name, q["id"]],
                        "prediction": "" if value is None else str(float(value)),
                    }
                )
            )
        (dest / f"{name}.json").write_text("\n".join(lines) + "\n")
    export(dest, FULL / "exports")


if __name__ == "__main__":
    steps = {"prepare": prepare, "run": run, "rerank": rerank, "report": report, "pack": pack, "check": check}
    if len(sys.argv) < 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]](*sys.argv[2:3])
