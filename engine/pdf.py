"""Read a PDF filing into pages of text. Table rows become "| name | figure | figure |".

A row is text on one line with wide gaps, where a later piece is a figure or
there are three or more pieces. Other text keeps the order of the file, so
two-column prose is not mixed. Scanned pages have no text and need OCR first.
"""

import math
import re
from dataclasses import dataclass

import pypdfium2 as pdfium
from pypdfium2 import raw

GAP = 1.0  # a gap wider than this many letter heights starts a new cell
SPACE = 0.15  # a gap wider than this is a space
FIGURE = re.compile(r"[\s$€£¥(+–—-]*(?:\d[\d,.]*|[–—-])[\s)%]*(?:\(\w\))?")
SIGN = re.compile(r"[$€£¥(\s]+")
CLOSE = re.compile(r"[)%\s]+")
DOTS = re.compile(r"(?:\s*\.){4,}")  # "Cash paid . . . . . 11,001"


@dataclass
class Piece:
    text: str
    left: float
    right: float
    middle: float
    height: float


def _turn(box, quarter):
    """The box as seen after undoing a clockwise turn by that many quarters."""
    left, bottom, right, top = box
    return [box, (-top, left, -bottom, right), (-right, -top, -left, -bottom), (bottom, -right, top, -left)][quarter]


def _letters(page):
    """(letter, box) in the order of the file, turned so that the text reads left to right."""
    text = page.get_textpage()
    count = text.count_chars()
    letters = [chr(raw.FPDFText_GetUnicode(text, i)) for i in range(count)]
    angles = [round(raw.FPDFText_GetCharAngle(text, i) / (math.pi / 2)) % 4 for i in range(0, count, 7)]
    quarter = max(set(angles), key=angles.count) if angles else 0
    for i, letter in enumerate(letters):
        yield letter, None if letter.isspace() or letter < " " else _turn(text.get_charbox(i, loose=True), quarter)


def _pieces(page):
    """Runs of letters on one line without a wide gap."""
    out, space = [], False
    for letter, box in _letters(page):
        if box is None:
            space = True
            continue
        left, bottom, right, top = box
        middle, height = (bottom + top) / 2, max(top - bottom, 0.1)
        last = out[-1] if out else None
        gap = (left - last.right) / max(height, last.height) if last else 0
        if last and abs(middle - last.middle) < 0.5 * max(height, last.height) and -0.5 < gap < GAP:
            last.text += (" " if gap > SPACE or (space and gap > 0.05) else "") + letter
            last.right = max(last.right, right)
        else:
            out.append(Piece(letter, left, right, middle, height))
        space = False
    return out


def _cells(line):
    """Texts of one line from left to right. "$", ")" and "%" belong to their figure."""
    cells = []
    for text in (DOTS.sub("", p.text).strip() for p in sorted(line, key=lambda p: p.left)):
        if not text:
            continue
        if cells and (SIGN.fullmatch(cells[-1]) or CLOSE.fullmatch(text)):
            cells[-1] += text if CLOSE.fullmatch(text) else f" {text}"
        else:
            cells.append(text)
    return cells


def page_text(page):
    pieces = _pieces(page)
    lines = []
    for i in sorted(range(len(pieces)), key=lambda i: -pieces[i].middle):
        p = pieces[i]
        if lines and abs(lines[-1][0] - p.middle) < 0.4 * p.height:
            lines[-1][1].append(i)
        else:
            lines.append((p.middle, [i]))
    out = []
    for _, members in lines:
        cells = _cells([pieces[i] for i in members])
        if len(cells) > 2 or (len(cells) == 2 and FIGURE.fullmatch(cells[1])):
            name = [""] if FIGURE.fullmatch(cells[0]) else []
            out.append((min(members), "| " + " | ".join(c.replace("|", "/") for c in name + cells) + " |"))
        else:
            out += [(i, DOTS.sub("", pieces[i].text).strip()) for i in members]
    return "\n".join(text for _, text in sorted(out) if text)


def read(path):
    """Text of every page, in order."""
    with pdfium.PdfDocument(path) as pdf:
        return [page_text(pdf[i]) for i in range(len(pdf))]
