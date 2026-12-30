"""Validate and export both wire formats. Single-context exports cannot measure MRR@3."""

import json
import math
import sys
import zipfile
from pathlib import Path

from bench.data import OUT, WEIGHT, everything, match

RESULTS = OUT.parent / "results/t2ragbench"


def validate(row, name, q, valid):
    if set(row) != {"id", "subset", "context_id", "prediction"} or row["id"] != q["id"] or row["subset"] != name:
        raise ValueError("Invalid submission fields, subset or ID order")
    c = row["context_id"]
    ids = [c] if isinstance(c, str) else c
    if not isinstance(ids, list) or not 1 <= len(ids) <= 3 or len(set(ids)) != len(ids) or not set(ids) <= valid:
        raise ValueError("Invalid context IDs")
    v = row["prediction"]
    if not isinstance(v, str) or (v != "" and not math.isfinite(float(v))):
        raise ValueError("Invalid prediction")
    return ids


def check(path=RESULTS):
    path = Path(path)
    if path.is_dir():
        source = path
    else:
        with zipfile.ZipFile(path) as z:
            if sorted(z.namelist()) != sorted(f"{name}.json" for name in WEIGHT) or z.testzip():
                raise ValueError("Expected exactly three intact JSON files")
            return score(zipfile.Path(z))
    return score(source)


def score(source):
    total, form, seen = [0, 0, 0], None, set()
    for name, part in everything().items():
        valid = {q["context_id"] for _, q in part}
        lines = (source / f"{name}.json").read_text(encoding="utf-8").splitlines()
        correct = rr = 0
        for line, (_, q) in zip(lines, part, strict=True):
            r = json.loads(line)
            ids = validate(r, name, q, valid)
            mode = "Hit@1" if isinstance(r["context_id"], str) else "MRR@3"
            if form and form != mode or (name, r["id"]) in seen:
                raise ValueError("Mixed formats or duplicate ID")
            form = mode
            seen.add((name, r["id"]))
            correct += match(r["prediction"], q["program_answer"])
            if q["context_id"] in ids:
                rr += 1 / (ids.index(q["context_id"]) + 1)
        print(f"{name} n={len(part)} NM={correct / len(part):.2%} {form}={rr / len(part):.2%}")
        total = [total[0] + correct, total[1] + rr, total[2] + len(part)]
    print(f"Overall {total[0]}/{total[2]} NM={total[0] / total[2]:.2%} {form}={total[1] / total[2]:.2%}")
    return total


def export(source=RESULTS, dest=OUT / "exports"):
    source, dest = Path(source), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    check(source)
    for mode in ("single", "ranked"):
        path = dest / f"t2ragbench-{mode}.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in WEIGHT:
                data = []
                for line in (source / f"{name}.json").read_text().splitlines():
                    r = json.loads(line)
                    if not isinstance(r["context_id"], list):
                        raise TypeError("Export requires original ranked results")
                    if mode == "single":
                        r["context_id"] = r["context_id"][0]
                    data.append(json.dumps(r))
                z.writestr(f"{name}.json", "\n".join(data) + "\n")
        check(path)


if __name__ == "__main__":
    export(*sys.argv[1:])
