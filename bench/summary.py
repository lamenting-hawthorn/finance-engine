"""CPU-only development report. Bootstrap entire source files together across subsets."""

import json
from collections import Counter

import numpy as np

from bench.data import WEIGHT, match, rows
from bench.longdev import key, questions
from bench.paired import RESULT, collect, index, report


def paired(records, sample):
    by_key = index(records, sample)
    names = list(WEIGHT)
    files = sorted({q["file_name"] for q in sample.values()})
    position = {name: i for i, name in enumerate(files)}
    sums = np.zeros((len(files), len(names), 3))
    wins = losses = 0
    for k, q in sample.items():
        r = by_key[k]
        a, b = [int(match(r[f], q["program_answer"])) for f in ("baseline", "reranked")]
        sums[position[q["file_name"]], names.index(k[0])] += [1, a, b]
        wins += b > a
        losses += b < a
    weights = np.array(list(WEIGHT.values())) / sum(WEIGHT.values())

    def aggregate(t):
        return (t[..., 1:] / t[..., :1] * weights[:, None]).sum(axis=-2) * 100

    rng = np.random.default_rng(12)
    scores = aggregate(sums.sum(axis=0))
    draws = []
    for _ in range(50):
        sample_ids = rng.integers(len(files), size=(100, len(files)))
        result = aggregate(sums[sample_ids].sum(axis=1))
        draws.extend(result[:, 1] - result[:, 0])
    return {
        "questions": len(records),
        "files": len(files),
        "wins": wins,
        "losses": losses,
        "weighted_nm": scores.round(3).tolist(),
        "delta_pp": round(float(scores[1] - scores[0]), 3),
        "paired_file_bootstrap_95_pp": np.percentile(draws, [2.5, 97.5]).round(3).tolist(),
    }


def long_reports():
    data = json.loads(RESULT.with_name("longdev-answers.json").read_text())
    docs = json.loads(RESULT.with_name("dev-reports.json").read_text())
    gold = {q["id"]: q for q in questions() if key(q) in docs}
    results = data["results"]
    if {r["id"] for r in results} != set(gold) or len(results) != len(gold):
        raise ValueError("Incomplete long-report pilot")
    counts = Counter()
    for r in results:
        a, b = [match(x, gold[r["id"]]["program_answer"]) for x in r["values"]]
        if [a, b] != r["matches"]:
            raise ValueError("Answer mismatch")
        counts.update(
            questions=1, flat_matches=a, hierarchical_matches=b, wins=b > a, losses=b < a, expanded=r["expanded"]
        )
        if "proxy_hits" in r:
            first, second = r["proxy_hits"]
            counts.update(aligned=1, flat_hit5=first, hierarchical_hit5=second)
    return dict(counts)


if __name__ == "__main__":
    sample, _ = collect()
    records = rows(RESULT)
    report(records, sample)
    stats = {"reader": paired(records, sample), "annual_reports": long_reports()}
    text = json.dumps(stats, indent=2)
    print(text)
    RESULT.with_name("development.json").write_text(text + "\n")
