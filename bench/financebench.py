"""FinanceBench: 150 questions over 360 real PDF filings. The second benchmark.

  python -m bench.financebench prepare    download the filings (about 700 MB)
  python -m bench.financebench run        answer the questions with the same engine and command path users get
  python -m bench.financebench sheet      write the answers for the judges
  python -m bench.financebench replay     check saved votes and page coverage without a GPU
  python -m bench.financebench report     score the judges' verdicts in a local report

Rules, fixed before the first run on 2026-12-27:
- Nothing is tuned on it. Search weights, prompt, model and settings are those of
  the T2-RAGBench run. The PDF reader was built on T2-RAGBench development pages.
- One run. Every question is searched over all 360 filings together, as in the
  paper's "shared store" setting. Company and year labels come from the dataset.
- Two judges mark each answer on their own with the rubric below. A third judge
  settles answers they disagree on. A failed request counts as wrong.
- For answers that are one figure, a program also checks sign, scale and value
  within 1%, as a control on the judges.
The data is CC BY-NC 4.0, so it is downloaded and never stored in this repo.
"""

import collections
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from bench.data import OUT, rows
from engine.ask import Engine, load, show
from engine.reader import Model

REVISION = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
HOME = OUT / "financebench"
RESULTS = OUT.parent / "results" / "financebench.jsonl"
SOURCE = "https://raw.githubusercontent.com/patronus-ai/financebench"
RUBRIC = """Mark each answer against the reference answer and its justification.
correct: it gives the same answer to the question. Rounding differences, another unit
  that is stated and right (1.577 billion for 1,577 million), and extra true detail are fine.
  A yes/no or a judgement must agree with the reference, and its stated reason must not
  contradict the reference's figures. A list must have the same items.
incorrect: a different figure, sign, scale, period or conclusion, or a required part is missing.
refusal: it says that the answer was not found.
Do not give credit for effort. Do not use outside knowledge to overrule the reference."""


def get(path):
    url = f"{SOURCE}/{REVISION}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def prepare():
    filings = HOME / "filings"
    filings.mkdir(parents=True, exist_ok=True)
    for name in ("financebench_open_source", "financebench_document_information"):
        if not (HOME / f"{name}.jsonl").exists():
            (HOME / f"{name}.jsonl").write_bytes(get(f"data/{name}.jsonl"))
    documents = {d["doc_name"]: d for d in rows(HOME / "financebench_document_information.jsonl")}
    with (filings / "labels.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["file", "company", "year"])
        out.writerows([f"{name}.pdf", d["company"], d["doc_period"]] for name, d in sorted(documents.items()))

    def fetch(name):
        path = filings / f"{name}.pdf"
        if not path.exists():
            path.write_bytes(get(f"pdfs/{name}.pdf"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, documents))
    start = time.time()
    pages, notes = load(filings)
    print(f"{len(documents)} filings, {len(pages)} pages, read in {time.time() - start:.0f} s", *notes, sep="\n")


def run(url="http://127.0.0.1:8000"):
    path = HOME / "answers.jsonl"
    if path.exists():
        raise SystemExit("answers.jsonl exists: the rules allow one run")
    engine, start = Engine(load(HOME / "filings")[0], Model(url, "inkling")), time.time()
    questions = rows(HOME / "financebench_open_source.jsonl")

    def one(q):
        begin = time.time()
        try:
            r = engine.ask(q["question"])
        except Exception as exc:  # noqa: BLE001 - counted as wrong
            r = {"kind": "crash", "error": repr(exc)[:300]}
        return {"id": q["financebench_id"], **r, "seconds": round(time.time() - begin, 1)}

    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(one, questions))
    path.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(len(out), "answered in", round(time.time() - start), "s;", collections.Counter(r["kind"] for r in out))


def said(r):
    return "(no answer: request failed)" if r["kind"] == "crash" else show(r)


def sheet():
    answers = {r["id"]: r for r in rows(HOME / "answers.jsonl")}
    items = [
        {
            "id": q["financebench_id"],
            "question": q["question"],
            "reference": q["answer"],
            "justification": q["justification"],
            "answer": said(answers[q["financebench_id"]]),
        }
        for q in rows(HOME / "financebench_open_source.jsonl")
    ]
    (HOME / "sheet.json").write_text(json.dumps({"rubric": RUBRIC, "items": items}, indent=1, ensure_ascii=False))


def figure(text):
    """The reference as one figure, or None if it is words."""
    m = re.fullmatch(
        r"\s*(-?)\$?\s*(-?[\d,]+(?:\.\d+)?|-?\.\d+)\s*(%|x)?\s*\.?(?:\s*(?:million|billion|USD millions?))?\s*",
        str(text),
    )
    return float((m[1] + m[2]).replace(",", "").replace("--", "-")) if m else None


def same(value, reference):
    """Right sign and value within 1%, or within the rounding of the reference. Percent may be a fraction."""
    return any(abs(value * k - reference) <= max(0.01 * abs(reference), 0.0051) for k in (1, 100))


def coverage(q, pages):
    evidence = {
        f"{e.get('evidence_doc_name') or q['doc_name']}.pdf, page {e['evidence_page_num'] + 1}"
        for e in q["evidence"]
    }
    seen = {p.split(", part")[0] for p in pages}
    return (
        bool(evidence & seen),
        bool(evidence) and evidence <= seen,
        any(p.startswith(q["doc_name"] + ".pdf, ") for p in seen),
    )


def replay():
    data = rows(RESULTS)
    if len(data) != 150 or len({r["id"] for r in data}) != 150:
        raise ValueError("Missing or duplicate verdicts")
    counts = collections.Counter()
    source = HOME / "financebench_open_source.jsonl"
    questions = {q["financebench_id"]: q for q in rows(source)} if source.exists() else {}
    for r in data:
        if questions and coverage(questions[r["id"]], r["pages"])[:2] != (r["any_page"], r["all_pages"]):
            raise ValueError("Coverage differs from the original evidence annotation")
        a, b, tie = r["judges"]
        valid = {"correct", "incorrect", "refusal"}
        if a not in valid or b not in valid or (tie is not None and tie not in valid):
            raise ValueError("Unknown verdict")
        if (a == b) != (tie is None) or (a if a == b else tie) != r["verdict"]:
            raise ValueError("Inconsistent adjudication")
        if r["all_pages"] and not r["any_page"]:
            raise ValueError("Inconsistent page coverage")
        counts.update([r["verdict"]])
        counts.update(
            agreement=a == b,
            any_page=r["any_page"],
            all_pages=r["all_pages"],
            correct_all=r["all_pages"] and r["verdict"] == "correct",
        )
    print(dict(counts))


def report():
    questions = rows(HOME / "financebench_open_source.jsonl")
    answers = {r["id"]: r for r in rows(HOME / "answers.jsonl")}
    first, second, third = (
        {r["id"]: r["verdict"] for r in rows(p)} if p.exists() else {}
        for p in (HOME / f"judge{i}.jsonl" for i in (1, 2, 3))
    )
    final, shown, control = {}, {}, []
    for q in questions:
        i, r = q["financebench_id"], answers[q["financebench_id"]]
        final[i] = first[i] if first[i] == second[i] else third[i]
        shown[i] = coverage(q, r.get("pages", []))
        reference = figure(q["answer"])
        if reference is not None and r.get("value") is not None:
            control.append(same(float(r["value"]), reference) == (final[i] == "correct"))
    agree = sum(first[i] == second[i] for i in final)
    print(
        f"judges agree on {agree}/{len(final)}; program agrees with the verdict on {sum(control)}/{len(control)} single figures"
    )
    for kind in ("all", "metrics-generated", "domain-relevant", "novel-generated"):
        ids = [q["financebench_id"] for q in questions if kind in ("all", q["question_type"])]
        count = collections.Counter(final[i] for i in ids)
        print(
            f"{kind:18} n={len(ids)} correct={count['correct'] / len(ids):.1%} incorrect={count['incorrect'] / len(ids):.1%} "
            f"refusal={count['refusal'] / len(ids):.1%} any page shown={sum(shown[i][0] for i in ids) / len(ids):.1%} "
            f"all pages shown={sum(shown[i][1] for i in ids)}/{len(ids)} "
            f"correct with all={sum(shown[i][1] and final[i] == 'correct' for i in ids)} "
            f"right filing shown={sum(shown[i][2] for i in ids) / len(ids):.1%}"
        )
    # No question, reference or filing text: only what our engine produced and how it was judged.
    (HOME / "verdicts.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "id": i,
                    "kind": answers[i]["kind"],
                    "value": answers[i].get("value"),
                    "unit": answers[i].get("unit"),
                    "pages": answers[i].get("pages"),
                    "verdict": final[i],
                    "judges": [first[i], second[i], third.get(i)],
                    "any_page": shown[i][0],
                    "all_pages": shown[i][1],
                }
            )
            + "\n"
            for i in final
        )
    )


if __name__ == "__main__":
    steps = {"prepare": prepare, "run": run, "sheet": sheet, "report": report, "replay": replay}
    if len(sys.argv) < 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]](*sys.argv[2:3])
