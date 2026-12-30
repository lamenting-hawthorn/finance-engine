"""Development-only retrieval comparison on report groups absent from the fitting half."""

import json
from collections import Counter
from pathlib import Path

from bench.data import DATA, half, rows
from engine.filings import FilingSearch
from engine.search import Page, Search


def filing(q):
    return q["file_name"].rsplit("/", 1)[0]


def compare():
    data = [q for split in ("train", "dev") for q in rows(DATA / "FinQA" / f"{split}.jsonl")]
    fit = {filing(q) for q in data if half(q) == "tune"}
    check = [q for q in data if filing(q) not in fit]
    assert check and all(half(q) == "check" for q in check)
    pages = {}
    for q in data:
        pid = f"{filing(q)}, page {q['page_number']}"
        pages.setdefault(
            q["context_id"], Page(pid, q["context"], q["company_name"], q.get("company_symbol"), q["report_year"])
        )
    assert len({p.id for p in pages.values()}) == len(pages)
    search = FilingSearch(list(pages.values()))
    counts = Counter()
    for q in check:
        gold = pages[q["context_id"]].id
        first = Search.find(search, q["question"], 5)
        second, reasons = search.retrieve(q["question"])
        for name, ranking in (("flat", first), ("hierarchical", second)):
            ids = [p.id for p, _ in ranking]
            counts[name + "_hit5"] += gold in ids
            counts[name + "_hit1"] += gold == ids[0]
            counts[name + "_rr3"] += 1 / (ids.index(gold) + 1) if gold in ids[:3] else 0
        counts["expanded"] += any(reason != "ranked" for reason in reasons.values())
    return dict(questions=len(check), reports=len({filing(q) for q in check}), pages=len(pages), **counts)


if __name__ == "__main__":
    stats = compare()
    print(stats)
    Path("results/dev-filings.json").write_text(json.dumps(stats, indent=2) + "\n")
