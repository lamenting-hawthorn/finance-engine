"""T2-RAGBench: download, check and load it. Also the organisers' Number Match.

  python -m bench.data        download the three datasets (about 160 MB) to .local/t2
"""

import hashlib
import json
import math
import random
import urllib.request
from pathlib import Path

from engine.search import Page

OUT = Path(__file__).parent.parent / ".local"
DATA = OUT / "t2"
REVISION = "adf7fe1541ac37351ce1142544d8e3b43010ed92"
SOURCE = f"https://huggingface.co/datasets/G4KMU/t2-ragbench/resolve/{REVISION}/data"
WEIGHT = {"FinQA": 8281, "ConvFinQA": 3458, "TAT-DQA": 11349}
FILES = {
    "FinQA/train": "5fcaf279e4e9cc93708e7f775d06f3f20d1bc142d2bb5b98545846eb84ede4e8",
    "FinQA/dev": "24048e3250d4178c7fb433aea21439dca23f62abbcbd00d415d9798902a544a5",
    "FinQA/test": "c2a7e3e35369836b64d1c521520189317e63b4ccf63c2e176736aff28a7aa95f",
    "ConvFinQA/all": "31dc9aa01a24eb27d082445c08c976580239311a305be6542b23059763cd9206",
    "TAT-DQA/train": "2ea02e3a7ae0961abe02fbeaad7344e611ac2ca312b1d4e9ff45a3e37814b167",
    "TAT-DQA/dev": "ee53ad7b17a423be629394f23f60875c376c7343ed3660cd7ebf7483bdfb0f0b",
    "TAT-DQA/test": "eb5e253778c8505b61b0718b1b474fadbf06edb150f98771d75ab688278e115b",
}


def download():
    for name, digest in FILES.items():
        path = DATA / f"{name}.jsonl"
        if not path.exists():
            subset, part = name.split("/")
            with urllib.request.urlopen(f"{SOURCE}/{subset}/{'turn_0' if part == 'all' else f'{part}/metadata'}.jsonl", timeout=300) as r:
                raw = r.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path} is not the expected file; delete it and run again")
        print("ok", name)


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def everything():
    """{set: [(split, row)]} for all 23,088 questions."""
    # ConvFinQA has no split of its own. Its pages come from FinQA, so use FinQA's split.
    split = {r["file_name"]: s for s in ("train", "dev", "test") for r in rows(DATA / f"FinQA/{s}.jsonl")}
    out = {name: [] for name in WEIGHT}
    for file in FILES:
        name, part = file.split("/")
        out[name] += [(split.get(r["file_name"], "none") if part == "all" else part, r) for r in rows(DATA / f"{file}.jsonl")]
    for name, count in WEIGHT.items():
        if len(out[name]) != count:
            raise SystemExit(f"{name} has {len(out[name])} questions, not {count}")
    return out


def pages_of(questions):
    """The page collection of one dataset, from all its questions."""
    out = {}
    for _, r in questions:
        out.setdefault(r["context_id"], Page(r["context_id"], r["context"], r["company_name"],
                                             r.get("company_symbol") or "", str(r["report_year"])))
    return [out[k] for k in sorted(out)]


def development(questions):
    """Questions that may be used for tuning. Test questions never are."""
    return [r for split, r in questions if split in ("train", "dev")]


def half(row):
    """Pages are split in two: 'tune' to work on, 'check' to confirm a change."""
    return "tune" if hashlib.sha256(row["file_name"].encode()).digest()[0] % 2 else "check"


def sample(questions, side):
    """The same 300 questions of one half, in the same order, for every run."""
    return random.Random(11).sample(sorted((q for q in questions if half(q) == side), key=lambda q: q["id"]), 300)


def match(prediction, reference):
    """The organisers' Number Match: sign and power of ten ignored, within 1%."""
    try:
        p, r = abs(float(prediction)), abs(float(reference))
    except (ValueError, TypeError):
        return False
    if not (math.isfinite(p) and math.isfinite(r)):
        return False
    if min(p, r) < 0.01:
        return max(p, r) < 0.01
    ratio = p / r
    scaled = ratio * 0.1 ** math.floor(math.log10(ratio))
    return abs((scaled * 0.1 if scaled > 5 else scaled) - 1) < 0.01


if __name__ == "__main__":
    download()
