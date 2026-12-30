"""A folder of filings + a question -> an answer with its figures, pages and calculation."""

import csv
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from .evidence import verify
from .filings import FilingSearch
from .reader import answer
from .search import Page

SHOWN = 5  # pages given to the model
LONGEST = 8000  # letters; longer pages are split so that all shown pages fit
NAMED = re.compile(r"(.+?)[ _-]+((?:19|20)\d{2})(?!\d)")
KINDS = (".pdf", ".txt", ".md")


def _parts(text):
    """Split a long page between lines."""
    parts = [""]
    for line in text.splitlines(keepends=True):
        for piece in (line[i : i + LONGEST] for i in range(0, len(line), LONGEST)):
            if len(parts[-1]) + len(piece) > LONGEST:
                parts.append("")
            parts[-1] += piece
    return parts


def _texts(path, cache):
    """Page texts of one file. PDF text is kept in the cache folder, so it is read once."""
    raw = path.read_bytes()
    if path.suffix.lower() != ".pdf":
        return raw.decode(errors="replace").split("\f")
    from . import pdf

    code = Path(pdf.__file__).read_bytes()
    saved = cache / f"{path.stem}-{hashlib.sha256(raw + code).hexdigest()[:12]}.json"
    if not saved.exists():
        texts = pdf.read(path)
        cache.mkdir(exist_ok=True)
        saved.write_text(json.dumps(texts))
    return json.loads(saved.read_text())


def _try_texts(path, cache):
    """(page texts, error). One broken file must not stop the others."""
    try:
        return _texts(path, cache), None
    except Exception as exc:  # noqa: BLE001 - PDF files fail in many ways
        return [], str(exc) or type(exc).__name__


def load(folder):
    """All pages of a folder, and notes about files that could not be used.

    Company and year matter a lot for finding pages. They come from labels.csv
    (columns file, company, year and optionally symbol) or from file names such
    as "Acme Tools_2019_10K.pdf".
    """
    folder, pages, notes, labels = Path(folder), [], [], {}
    if (folder / "labels.csv").exists():
        with (folder / "labels.csv").open(newline="", encoding="utf-8-sig") as f:
            labels = {row["file"]: row for row in csv.DictReader(f)}
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in KINDS)
    if len(paths) > 1:
        with ProcessPoolExecutor() as pool:
            read = list(pool.map(_try_texts, paths, repeat(folder / ".pages")))
    else:
        read = [_try_texts(p, folder / ".pages") for p in paths]
    for path, (texts, error) in zip(paths, read, strict=True):
        named = NAMED.match(path.stem)
        label = labels.get(path.name) or (
            {"company": named[1].replace("_", " "), "year": named[2]} if named else {}
        )
        if not label:
            notes.append(f"{path.name}: company and year are unknown; add the file to labels.csv")
        if error:
            notes.append(f"{path.name}: could not be read ({error})")
            continue
        empty = sum(not t.strip() for t in texts)
        if empty > len(texts) / 2:
            notes.append(f"{path.name}: {empty} of {len(texts)} pages have no text; scanned pages need OCR first")
        for number, text in enumerate(texts, 1):
            for i, part in enumerate(_parts(text)):
                if part.strip():
                    name = f"{path.name}, page {number}" + (f", part {i + 1}" if i else "")
                    pages.append(Page(name, part, label.get("company"), label.get("symbol"), label.get("year")))
    return pages, notes


class Engine:
    def __init__(self, pages, model, reranker=None):
        self.search, self.model, self.reranker = FilingSearch(pages), model, reranker

    def ask(self, question):
        """The reader's answer, plus the pages shown and warnings a person should see."""
        found, reasons = self.search.retrieve(question, SHOWN, self.reranker)
        pages = [page for page, _ in found]
        result = answer(self.model, question, [(p.title or p.id, p.text) for p in pages])
        for item in result["inputs"]:
            item["source"] = pages[item["found"] - 1].id if item.get("found") else None
        confidence = verify(result, pages, question)
        companies, warnings = self.search.named(question), []
        if not companies:
            warnings.append("No known company in the question, so pages of all companies were searched.")
        if result["kind"] in ("not_found", "failed"):
            warnings.append("The pages found do not answer the question.")
        elif result["kind"] == "text":
            warnings.append("This is an answer in words. Its figures were not checked against the pages.")
        elif not result["grounded"]:
            warnings.append("One or more evidence checks failed. Check before use.")
        if result["value"] is not None:
            warnings.extend(confidence["reasons"])
        return {
            "question": question,
            "retrieval": reasons,
            "evidence_support": confidence,
            **result,
            "companies": companies,
            "pages": [p.id for p in pages],
            "warnings": warnings,
        }


def show(result):
    """The result as text for a person."""
    kind, value = result["kind"], result["value"]
    if kind in ("not_found", "failed"):
        said = "not found"
    elif kind == "text":
        said = result["text"]
    elif kind == "yes_no":
        said = "yes" if value else "no"
    else:
        said = f"{value:.0f}" if kind == "year" else f"{value:,.4f}".rstrip("0").rstrip(".")
        if result["unit"] and kind != "year":
            said += f" {result['unit']}"
    lines = [f"Answer: {said}"]
    if value is not None:
        lines.append(f"Calculation: {result['expression']}")
    for i in result["inputs"]:
        lines.append(f"  {i['name']} = {i['value']}  ({i['where']})  {i['source'] or 'NOT FOUND ON THE PAGES'}")
    if not result["inputs"]:
        lines.append("Pages read: " + "; ".join(result["pages"]))
    if "evidence_support" in result:
        lines.append(f"Evidence support: {result['evidence_support']['score']}/100 (not a probability)")
    return "\n".join(lines + [f"Note: {w}" for w in result["warnings"]])
