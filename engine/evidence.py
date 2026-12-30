"""Conservative evidence checks. Scores measure support, never probability of correctness."""

import ast
import math
import re

from .calc import PRINTED, evaluate, number
from .search import terms, years

SCALES = {"thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
CURRENCY = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
CODES = re.compile(r"\b(?:usd|eur|gbp|jpy|cad|aud|cny)\b|[$€£¥]", re.IGNORECASE)


def scale(text):
    m = re.search(r"\b(thousand|million|billion|trillion)s?\b", text, re.IGNORECASE)
    return SCALES[m[1].lower()] if m else None


def currency(text):
    m = CODES.search(text)
    return CURRENCY.get(m[0], m[0].upper()) if m else None


def locate(item, pages):
    """Match on the cited page, retaining the line reference but no filing text."""
    found = item.get("found")
    if not found:
        return {}, ["missing figure"]
    issues = [] if found == item["page"] else ["different page from citation"]
    value = number(item["value"])
    if not re.search(r"\d", item["value"]):
        return {}, issues + ["dash may mean zero or missing"]
    lines = [" ".join(line.split()) for line in pages[found - 1].text.splitlines()]
    labels = {t for t in terms(item["where"]) if not t[0].isdigit()}
    matches = []
    for i, line in enumerate(lines):
        for m in PRINTED.finditer(line):
            if float(m["figure"].replace(",", "")) == abs(value):
                actual = number(m[0])
                overlap = len(labels & set(terms(line)))
                matches.append((overlap, actual == value, i, m))
    if not matches:
        return {}, issues + ["no complete numeric token"]
    best = max(x[0] for x in matches)
    tied = [x for x in matches if x[0] == best]
    if len(tied) > 1:
        issues.append("ambiguous figure")
    _, signed, i, token = tied[0]
    if not signed:
        issues.append("sign mismatch")
    if not best:
        issues.append("row label unconfirmed")
    context = "\n".join(lines[max(0, i - 12) : i + 1])
    requested_years = years(item["where"])
    column = lines[i][: token.start()].count("|")
    column_years = set()
    if requested_years and column:
        for previous in reversed(lines[max(0, i - 15) : i]):
            cells = previous.split("|")
            if column < len(cells) and len(years(previous)) >= 2 and years(cells[column]):
                column_years = years(cells[column])
                break
    if column_years and not column_years.intersection(requested_years):
        issues.append("year column mismatch")
    elif requested_years - years(context):
        issues.append("period unconfirmed")
    header = next(
        (
            line
            for line in reversed(lines[max(0, i - 40) : i])
            if re.search(
                r"\bin\s+(?:USD |EUR |GBP |\$ )?(?:thousand|million|billion|trillion)s?\b", line, re.IGNORECASE
            )
        ),
        "",
    )
    suffix = lines[i][token.end() :].lstrip()
    inline = re.match(r"(?:thousand|million|billion|trillion)s?\b", suffix, re.IGNORECASE)
    percent = "%" in token[0] or bool(re.match(r"percent\b", suffix, re.IGNORECASE))
    if "%" in item["value"] and not percent:
        issues.append("percentage unconfirmed")
    return {
        "line": i + 1,
        "scale": None if percent else scale(inline[0] if inline else header),
        "currency": None if percent else currency(token[0]) or currency(header),
        "percent": percent,
        "signed": signed,
    }, issues


def verify(result, pages, question):
    if result["value"] is None:
        result["grounded"] = False
        return {"score": 0, "reasons": ["no numeric result"]}
    issues, supported = [], 0
    if not result["grounded"]:
        issues.append("unsupported input or constant")
    inputs = result["inputs"]
    for item in inputs:
        evidence, flags = locate(item, pages)
        item["evidence"] = evidence
        issues.extend(f"{item['name']}: {flag}" for flag in flags)
        supported += not flags
    unit = result["unit"]
    requested = (
        scale(question)
        if re.search(r"\bin\s+(?:\w+\s+)?(?:thousand|million|billion|trillion)s?\b", question, re.IGNORECASE)
        else None
    )
    target = scale(unit)
    if result["kind"] in {"number", "percent"} and len(inputs) == 1:
        source = number(inputs[0]["value"])
        magnitude = re.search(r"\b(?:absolute|magnitude|unsigned)\b", question, re.IGNORECASE)
        if not magnitude and source * result["value"] < 0:
            issues.append("calculation reversed the source sign")
        if source and result["value"] == 0 and inputs[0]["name"] not in result["expression"]:
            issues.append("calculation ignored the cited figure")
    if requested and target != requested and result["kind"] == "number":
        issues.append("requested scale differs from answer")
    currencies = {i["evidence"].get("currency") for i in inputs} - {None}
    if len(currencies) > 1 or (currency(unit) and currencies and currency(unit) not in currencies):
        issues.append("currency mismatch")
    if (
        result["kind"] == "percent"
        and len(inputs) == 1
        and result["expression"].strip() == inputs[0]["name"]
        and not inputs[0]["evidence"].get("percent")
    ):
        issues.append("percentage source unconfirmed")
    if result["kind"] == "percent" and not re.search(r"%|percent", unit, re.IGNORECASE):
        issues.append("percentage unit missing")
    if result["kind"] == "percent" and len({i["evidence"].get("scale") for i in inputs} - {None}) > 1:
        issues.append("mixed scales in percentage calculation")
    if result["kind"] == "number" and inputs:
        scales = {i["name"]: i["evidence"].get("scale") for i in inputs}
        if (
            len(inputs) == 1
            and inputs[0]["evidence"].get("percent")
            and not re.search(r"%|percent", unit, re.IGNORECASE)
        ):
            issues.append("percentage reported as a number")
        tree = ast.parse(result["expression"].strip(), mode="eval")
        additive = all(
            isinstance(
                n,
                (ast.Expression, ast.Name, ast.Load, ast.BinOp, ast.Add, ast.Sub, ast.UnaryOp, ast.USub, ast.UAdd),
            )
            for n in ast.walk(tree)
        )
        if any(scales.values()) and additive:
            if not all(scales.values()) or not target:
                issues.append("scale unconfirmed")
            else:
                adjusted = {i["name"]: number(i["value"]) * scales[i["name"]] / target for i in inputs}
                if not math.isclose(evaluate(result["expression"], adjusted), result["value"], abs_tol=1e-9):
                    issues.append("scale mismatch")
        elif (
            len(inputs) == 1
            and target
            and all(scales.values())
            and isinstance(tree.body, ast.BinOp)
            and (
                isinstance(tree.body.op, (ast.Mult, ast.Div))
                and isinstance(tree.body.left, ast.Name)
                and isinstance(tree.body.right, ast.Constant)
            )
        ):
            item = inputs[0]
            expected = number(item["value"]) * scales[item["name"]] / target
            if not math.isclose(expected, result["value"], abs_tol=1e-9):
                issues.append("scale conversion mismatch")
        elif len(set(scales.values()) - {None}) > 1:
            issues.append("mixed scales need conversion review")
        elif target and any(s and s != target for s in scales.values()):
            issues.append("scale conversion unconfirmed")
        elif target and not any(scales.values()):
            issues.append("source scale missing")
    if not inputs:
        issues.append("no cited inputs")
    if issues:
        result["grounded"] = False
    fraction = supported / max(1, len(inputs))
    return {"score": round(100 * fraction * (0.5 if issues else 1)), "reasons": issues}
