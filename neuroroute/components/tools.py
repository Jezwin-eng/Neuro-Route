"""Calculator tool: runs a tiny arithmetic "program" written by a model, safely.

Nothing is exec()'d or eval()'d. The text is parsed with `ast` and only numbers,
previously assigned names, + - * / // % **, parentheses and a few math functions are
evaluated. Magnitudes are capped so no input can blow up memory or time.

Program format (what the model is asked to write):
    a = 12 * 3
    b = a - 5
    answer = b / 2
"""

from __future__ import annotations

import ast
import math
import operator
import re

MAX_ABS = 1e18
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "int": int, "float": float,
          "sqrt": math.sqrt, "floor": math.floor, "ceil": math.ceil}


class CalcError(ValueError):
    pass


def _check(x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise CalcError("not a number")
    if isinstance(x, float) and not math.isfinite(x):
        raise CalcError("non-finite result")
    if abs(x) > MAX_ABS:
        raise CalcError("number too large")
    return x


def _ev(node: ast.AST, env: dict[str, float], depth: int = 0) -> float:
    if depth > 30:
        raise CalcError("expression too deep")
    if isinstance(node, ast.Expression):
        return _ev(node.body, env, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("only numbers are allowed")
        return _check(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise CalcError(f"unknown name {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _check(_UN[type(node.op)](_ev(node.operand, env, depth + 1)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _ev(node.left, env, depth + 1), _ev(node.right, env, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(b) > 64:
            raise CalcError("exponent too large")
        try:
            return _check(_BIN[type(node.op)](a, b))
        except ZeroDivisionError:
            raise CalcError("division by zero") from None
        except OverflowError:
            raise CalcError("overflow") from None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords and 1 <= len(node.args) <= 3):
        try:
            return _check(_FUNCS[node.func.id](*[_ev(a, env, depth + 1) for a in node.args]))
        except (ValueError, TypeError) as e:
            raise CalcError(f"bad call: {e}") from None
    raise CalcError(f"unsupported syntax: {type(node).__name__}")


_FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.S | re.I)
_ASSIGN = re.compile(r"^([A-Za-z_]\w*)\s*=\s*(.+)$")


def run_program(text: str, max_lines: int = 30, max_len: int = 200) -> tuple[float | None, str | None]:
    """Return (answer, None) or (None, error). The answer is `answer` if assigned, else the last value."""
    m = _FENCE.search(text)
    body = m.group(1) if m else text
    lines = [l.strip() for l in body.splitlines() if l.strip() and not l.strip().startswith("#")]
    if not lines:
        return None, "empty program"
    if len(lines) > max_lines:
        return None, "program too long"
    env: dict[str, float] = {}
    last: float | None = None
    for line in lines:
        if len(line) > max_len:
            return None, "line too long"
        name, expr = None, line
        am = _ASSIGN.match(line)
        if am:
            name, expr = am.group(1), am.group(2)
            if name in _FUNCS:
                return None, f"cannot assign to {name!r}"
        expr = expr.replace("\u00d7", "*").replace("\u00f7", "/").replace("$", "").strip()
        try:
            val = _ev(ast.parse(expr, mode="eval"), env)
        except SyntaxError:
            return None, f"syntax error in {line!r}"
        except CalcError as e:
            return None, str(e)
        if name:
            env[name] = val
        last = val
    ans = env.get("answer", last)
    return (float(ans), None) if ans is not None else (None, "no value")


def format_number(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.6g}"