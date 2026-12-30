"""Development reports only. Retrieve without gold and align excerpt numbers for scoring separately."""

import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from bench.data import DATA, OUT, half, match, rows
from engine.ask import Engine, load
from engine.reader import Model, answer
from engine.search import Search

HOME = OUT / "longdev"
REPORTS = [
    "SLB_2012",
    "TROW_2010",
    "BLK_2014",
    "MRO_2017",
    "KHC_2016",
    "AWK_2013",
    "HII_2014",
    "AAL_2013",
    "BDX_2018",
    "DISH_2013",
    "LKQ_2016",
    "SYY_2019",
]
NASDAQ = {"TROW", "KHC", "AAL", "DISH", "LKQ"}
MANIFEST = OUT.parent / "results/dev-reports.json"


def key(q):
    return f"{q['company_symbol']}_{q['report_year']}"


def questions():
    dev = rows(DATA / "FinQA/dev.jsonl")
    fit = {key(q) for q in dev + rows(DATA / "FinQA/train.jsonl") if half(q) == "tune"}
    if fit.intersection(REPORTS):
        raise ValueError("A report was in the retrieval fitting half")
    return [q for q in dev if key(q) in REPORTS]


def prepare():
    import csv

    HOME.mkdir(exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    labels = {key(q): q for q in questions()}
    with (HOME / "labels.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["file", "company", "symbol", "year"])
        for name in REPORTS:
            if manifest and name not in manifest:
                continue
            sym, year = name.split("_")
            exchange = "NASDAQ" if sym in NASDAQ else "NYSE"
            url = f"https://www.annualreports.com/HostedData/AnnualReportArchive/{sym[0].lower()}/{exchange}_{name}.pdf"
            path = HOME / f"{name}.pdf"
            if not path.exists():
                try:
                    with urllib.request.urlopen(url, timeout=40) as response:
                        raw = response.read()
                except OSError:
                    if manifest:
                        raise
                    print(name, "unavailable")
                    continue
                if not raw.startswith(b"%PDF"):
                    if manifest:
                        raise ValueError(name)
                    print(name, "no PDF")
                    continue
                path.write_bytes(raw)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if manifest and digest != manifest[name]["sha256"]:
                raise ValueError(name)
            w.writerow([path.name, labels[name]["company_name"], sym, year])
            print(name, path.stat().st_size)
            yield name, {"url": url, "sha256": digest}


def numbers(text):
    return set(re.findall(r"(?<!\d)\d{3,}(?:\.\d+)?|\d+\.\d+", text.replace(",", ""))) - set(
        map(str, range(1900, 2101))
    )


def evaluate(url):
    docs = json.loads(MANIFEST.read_text())
    actual = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in HOME.glob("*.pdf")}
    if actual != {k: v["sha256"] for k, v in docs.items()}:
        raise ValueError("Unexpected PDF set. Run --prepare in a clean folder")
    pages, notes = load(HOME)
    if notes:
        raise ValueError("Unreadable report")
    qs = [q for q in questions() if key(q) in docs]
    model = Model(url, "inkling") if url else None
    engine = Engine(pages, model)
    digits = {p.id: numbers(p.text) for p in pages}

    def one(q):
        query = q["question"]
        flat = [p for p, _ in Search.find(engine.search, query, 5)]
        new, reasons = engine.search.retrieve(query)
        new = [p for p, _ in new]
        ids = [[p.id for p in group] for group in (flat, new)]
        r = {
            "id": q["id"],
            "flat": ids[0],
            "hierarchy": ids[1],
            "expanded": any(v != "ranked" for v in reasons.values()),
        }
        if url:
            enhanced = engine.ask(query)
            baseline = enhanced if ids[0] == ids[1] else answer(model, query, [(p.title, p.text) for p in flat])
            r.update(values=[baseline["value"], enhanced["value"]])
            r["matches"] = [match(x, q["program_answer"]) for x in r["values"]]
        gold = numbers(q["context"])
        overlaps = [(len(gold & nums), pid) for pid, nums in digits.items() if pid.startswith(key(q) + ".pdf, ")]
        best = sorted(overlaps, reverse=True)
        if best and best[0][0] >= max(4, 0.6 * len(gold)) and (len(best) == 1 or best[0][0] > best[1][0]):
            r["proxy_hits"] = [best[0][1] in group for group in ids]
        return r

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(one, qs))
    suffix = "answers" if url else "search"
    path = OUT.parent / f"results/longdev-{suffix}.json"
    path.write_text(json.dumps({"pages": len(pages), "reports": len(docs), "results": results}, indent=2))
    print(
        len(pages),
        len(qs),
        Counter(tuple(r.get("proxy_hits", [])) for r in results),
        Counter(tuple(r.get("matches", [])) for r in results),
        sum(r["expanded"] for r in results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--url")
    args = parser.parse_args()
    if args.prepare:
        downloaded = dict(prepare())
        if not downloaded:
            raise SystemExit("No PDFs")
        MANIFEST.write_text(json.dumps(downloaded, indent=2))
    else:
        evaluate(args.url)
