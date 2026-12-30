"""Small, safe calculator. The model chooses figures; this code does the maths."""

import ast
import math
import operator
import re

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
COMPARE = {
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _pick(best):
    def choose(options):
        if not isinstance(options, dict) or not options:
            raise ValueError("argmax/argmin need {label: value}")
        return best(options, key=options.get)

    return choose


def _flat(args):
    return list(args[0]) if len(args) == 1 and isinstance(args[0], list) else list(args)


FUNCTIONS = {
    "sum": lambda *a: sum(_flat(a)),
    "avg": lambda *a: sum(_flat(a)) / len(_flat(a)),
    "min": lambda *a: min(_flat(a)),
    "max": lambda *a: max(_flat(a)),
    "count": lambda *a: sum(x is not False for x in _flat(a)),
    "abs": abs,
    "argmax": _pick(max),
    "argmin": _pick(min),
}


FIGURE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
PRINTED = re.compile(
    rf"(?P<sign>[-–−(]?)\s*[$€£¥]?\s*(?P<inner>[-–−(]?)\s*(?P<figure>{FIGURE})\s*%?\s*\)?\s*%?"
)


def number(text):
    """Read a figure as printed in a filing. Brackets mean negative, a dash zero."""
    s = str(text).strip()
    if re.fullmatch(r"[$€£¥\s]*[-–—][\s%]*", s):
        return 0.0
    # Some tables print a negative twice, as "-9 ( 9 )". Read it once.
    twice = re.fullmatch(r"(.+?)\s*\(\s*(.+?)\s*\)", s)
    if twice and re.findall(FIGURE, twice[1]) == re.findall(FIGURE, twice[2]) != []:
        s = twice[1]
    found = re.findall(FIGURE, s)
    if len(found) != 1:
        raise ValueError(f"not a single figure: {text!r}")
    value = float(found[0].replace(",", ""))
    printed = PRINTED.search(s)
    return -value if printed["sign"] or printed["inner"] else value


def evaluate(expression, names):
    """Evaluate arithmetic, comparisons and a few list functions. Nothing else."""
    if len(expression) > 2000:
        raise ValueError("expression too long")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"unknown name {node.id}")
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(left, list | dict) or isinstance(right, list | dict):
                raise ValueError("arithmetic needs numbers, not lists")
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.Not):
                return not value
        if isinstance(node, ast.Compare):
            left = visit(node.left)
            for op, item in zip(node.ops, node.comparators, strict=True):
                right = visit(item)
                if type(op) not in COMPARE:
                    raise ValueError("unsupported comparison")
                if not COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            values = [visit(v) for v in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.IfExp):
            return visit(node.body) if visit(node.test) else visit(node.orelse)
        if isinstance(node, ast.List | ast.Tuple):
            return [visit(v) for v in node.elts]
        if isinstance(node, ast.Dict) and None not in node.keys:
            keys = [visit(k) for k in node.keys]
            if len(set(keys)) != len(keys):
                raise ValueError("repeated label")
            return dict(zip(keys, map(visit, node.values), strict=True))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
        ):
            return FUNCTIONS[node.func.id](*map(visit, node.args))
        raise ValueError(f"unsupported expression part {type(node).__name__}")

    try:
        result = visit(ast.parse(expression.strip(), mode="eval"))
    except (SyntaxError, TypeError, ArithmeticError, RecursionError, MemoryError) as exc:
        raise ValueError(f"cannot evaluate: {exc}") from exc
    if isinstance(result, bool):
        return result
    if not isinstance(result, int | float) or not math.isfinite(result):
        raise ValueError("result is not one finite number")
    return result
