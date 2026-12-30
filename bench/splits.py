"""Audit the frozen release separately from development. No tuning or model selection."""

import json
from collections import Counter

from bench.data import OUT, everything, half, match
from bench.submission import RESULTS


def audit():
    report = {}
    for name, part in everything().items():
        predictions = (RESULTS / f"{name}.json").read_text().splitlines()
        counts = Counter()
        fit_files = set()
        test_files = set()
        for (split, q), line in zip(part, predictions, strict=True):
            r = json.loads(line)
            if r["id"] != q["id"] or split not in {"train", "dev", "test"}:
                raise ValueError("ID mismatch or unknown split")
            counts[split] += 1
            if split in {"train", "dev"}:
                counts["development_pool"] += 1
                if half(q) == "tune":
                    counts["fit_half"] += 1
                    fit_files.add(q["file_name"])
            elif name != "ConvFinQA":
                test_files.add(q["file_name"])
                counts["test_matches"] += match(r["prediction"], q["program_answer"])
        counts["fit_test_filename_overlap"] = len(fit_files & test_files)
        report[name] = dict(counts)
    return report


if __name__ == "__main__":
    result = json.dumps(audit(), indent=2)
    print(result)
    (OUT.parent / "results/split-audit.json").write_text(result + "\n")
