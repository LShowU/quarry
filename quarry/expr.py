"""Bound expressions, evaluation and expression helpers.

After binding, every column reference is either a :class:`ColRef` (index into
the current row tuple) or an :class:`OuterRef` (index into a row of an
enclosing query, ``level`` 1 = immediately enclosing).  Subqueries become
:class:`BoundSubquery` nodes that execute a physical plan on demand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from . import ast_nodes as ast
from .errors import BinderError, ExecutionError, QuarryError


# ----------------------------------------------------------------------- nodes
@dataclass
class ColRef:
    index: int
    name: str
    type: str | None = None
    table: str | None = None


@dataclass
class OuterRef:
    level: int
    index: int
    name: str
    type: str | None = None
    table: str | None = None


@dataclass
class BoundSubquery:
    kind: str  # "scalar" | "exists" | "in"
    plan: object
    lhs: object | None = None
    negated: bool = False
    correlated: bool = True
    cache: list | None = None


AGG_FUNCS = {"count", "sum", "avg", "min", "max"}
SCALAR_FUNCS = {
    "coalesce", "ifnull", "nullif", "lower", "upper", "length", "abs", "round",
    "substr", "substring", "trim", "ltrim", "rtrim", "typeof", "concat", "mod",
}


# ------------------------------------------------------------------- formatting
def _literal_repr(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return repr(value)


def format_expr(expr: object) -> str:
    if isinstance(expr, ast.Literal):
        return _literal_repr(expr.value)
    if isinstance(expr, ColRef):
        return expr.name if not expr.table else f"{expr.table}.{expr.name}"
    if isinstance(expr, OuterRef):
        return f"outer.{expr.name}"
    if isinstance(expr, BoundSubquery):
        return "<subquery>"
    if isinstance(expr, ast.Column):
        return expr.label()
    if isinstance(expr, ast.Star):
        return "*" if not expr.table else f"{expr.table}.*"
    if isinstance(expr, ast.Unary):
        inner = format_expr(expr.operand)
        return f"NOT ({inner})" if expr.op == "NOT" else f"{expr.op}{inner}"
    if isinstance(expr, ast.Binary):
        return f"({format_expr(expr.left)} {expr.op} {format_expr(expr.right)})"
    if isinstance(expr, ast.IsNull):
        return f"({format_expr(expr.expr)} IS {'NOT ' if expr.negated else ''}NULL)"
    if isinstance(expr, ast.Between):
        kw = "NOT BETWEEN" if expr.negated else "BETWEEN"
        return f"({format_expr(expr.expr)} {kw} {format_expr(expr.low)} AND {format_expr(expr.high)})"
    if isinstance(expr, ast.InList):
        kw = "NOT IN" if expr.negated else "IN"
        return f"({format_expr(expr.expr)} {kw} ({', '.join(format_expr(i) for i in expr.items)}))"
    if isinstance(expr, ast.InSubquery):
        kw = "NOT IN" if expr.negated else "IN"
        return f"({format_expr(expr.expr)} {kw} <subquery>)"
    if isinstance(expr, ast.Like):
        kw = "NOT LIKE" if expr.negated else "LIKE"
        return f"({format_expr(expr.expr)} {kw} {format_expr(expr.pattern)})"
    if isinstance(expr, ast.Func):
        if expr.star:
            return f"{expr.name}(*)"
        inner = ", ".join(format_expr(a) for a in expr.args)
        return f"{expr.name}({'DISTINCT ' if expr.distinct else ''}{inner})"
    if isinstance(expr, ast.Case):
        parts = ["CASE"]
        if expr.operand is not None:
            parts.append(format_expr(expr.operand))
        for when, then in expr.whens:
            parts.append(f"WHEN {format_expr(when)} THEN {format_expr(then)}")
        if expr.else_ is not None:
            parts.append(f"ELSE {format_expr(expr.else_)}")
        parts.append("END")
        return " ".join(parts)
    if isinstance(expr, ast.Subquery):
        return "(SELECT ...)"
    if isinstance(expr, ast.Exists):
        return "EXISTS (SELECT ...)"
    return repr(expr)


# ------------------------------------------------------------------ tree utils
def expr_nodes(expr: object) -> list[object]:
    """All nodes of an expression tree in pre-order (does not enter subqueries)."""
    out: list[object] = []

    def visit(node: object) -> None:
        out.append(node)
        for child in _children(node):
            visit(child)

    visit(expr)
    return out


def _children(node: object) -> list[object]:
    if isinstance(node, ast.Unary):
        return [node.operand]
    if isinstance(node, ast.Binary):
        return [node.left, node.right]
    if isinstance(node, ast.IsNull):
        return [node.expr]
    if isinstance(node, ast.Between):
        return [node.expr, node.low, node.high]
    if isinstance(node, ast.InList):
        return [node.expr, *node.items]
    if isinstance(node, ast.InSubquery):
        return [node.expr]
    if isinstance(node, ast.Like):
        return [node.expr, node.pattern]
    if isinstance(node, ast.Func):
        return list(node.args)
    if isinstance(node, ast.Case):
        kids: list[object] = []
        if node.operand is not None:
            kids.append(node.operand)
        for when, then in node.whens:
            kids.append(when)
            kids.append(then)
        if node.else_ is not None:
            kids.append(node.else_)
        return kids
    if isinstance(node, BoundSubquery):
        return [node.lhs] if node.lhs is not None else []
    return []


def split_and(expr: object | None) -> list[object]:
    if expr is None:
        return []
    if isinstance(expr, ast.Binary) and expr.op == "AND":
        return split_and(expr.left) + split_and(expr.right)
    return [expr]


def combine_and(parts: list[object]) -> object | None:
    if not parts:
        return None
    result = parts[0]
    for part in parts[1:]:
        result = ast.Binary("AND", result, part)
    return result


def ref_indices(expr: object) -> set[int]:
    out: set[int] = set()
    for node in expr_nodes(expr):
        if isinstance(node, ColRef):
            out.add(node.index)
    return out


def has_subquery(expr: object) -> bool:
    return any(isinstance(node, BoundSubquery) for node in expr_nodes(expr))


def has_outer_ref(expr: object) -> bool:
    return any(isinstance(node, OuterRef) for node in expr_nodes(expr))


def remap_expr(expr: object, mapping: dict[int, object]) -> object:
    """Rewrite ColRefs through ``mapping`` (old index -> new index or expression)."""
    if isinstance(expr, ColRef):
        new = mapping.get(expr.index)
        if new is None:
            return expr
        if isinstance(new, int):
            return ColRef(new, expr.name, expr.type, expr.table)
        return new
    if isinstance(expr, (ast.Literal, OuterRef, BoundSubquery)):
        return expr
    if isinstance(expr, ast.Unary):
        return ast.Unary(expr.op, remap_expr(expr.operand, mapping))
    if isinstance(expr, ast.Binary):
        return ast.Binary(expr.op, remap_expr(expr.left, mapping), remap_expr(expr.right, mapping))
    if isinstance(expr, ast.IsNull):
        return ast.IsNull(remap_expr(expr.expr, mapping), expr.negated)
    if isinstance(expr, ast.Between):
        return ast.Between(
            remap_expr(expr.expr, mapping), remap_expr(expr.low, mapping), remap_expr(expr.high, mapping), expr.negated
        )
    if isinstance(expr, ast.InList):
        return ast.InList(remap_expr(expr.expr, mapping), [remap_expr(i, mapping) for i in expr.items], expr.negated)
    if isinstance(expr, ast.Like):
        return ast.Like(remap_expr(expr.expr, mapping), remap_expr(expr.pattern, mapping), expr.negated)
    if isinstance(expr, ast.Func):
        return ast.Func(expr.name, [remap_expr(a, mapping) for a in expr.args], expr.distinct, expr.star)
    if isinstance(expr, ast.Case):
        return ast.Case(
            remap_expr(expr.operand, mapping) if expr.operand is not None else None,
            [(remap_expr(w, mapping), remap_expr(t, mapping)) for w, t in expr.whens],
            remap_expr(expr.else_, mapping) if expr.else_ is not None else None,
        )
    return expr


def is_constant_expr(expr: object) -> bool:
    for node in expr_nodes(expr):
        if isinstance(node, (ColRef, OuterRef, BoundSubquery)):
            return False
    return True


# -------------------------------------------------------------------- 3VL etc.
def type_label(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT"
    if isinstance(value, float):
        return "REAL"
    if isinstance(value, str):
        return "TEXT"
    return type(value).__name__.upper()


def _as_number(value: object, what: str) -> int | float:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    raise ExecutionError(f"{what} expects a number, got {type_label(value)}")


def _compare(a: object, b: object, op: str) -> bool:
    if isinstance(a, bool):
        a = int(a)
    if isinstance(b, bool):
        b = int(b)
    if isinstance(a, str) and isinstance(b, str):
        pass
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        pass
    else:
        raise ExecutionError(f"cannot compare {type_label(a)} with {type_label(b)}")
    if op == "=":
        return a == b
    if op == "!=":
        return a != b
    if op == "<":
        return a < b  # type: ignore[operator]
    if op == "<=":
        return a <= b  # type: ignore[operator]
    if op == ">":
        return a > b  # type: ignore[operator]
    if op == ">=":
        return a >= b  # type: ignore[operator]
    raise ExecutionError(f"unknown comparison operator: {op}")


def truth3(value: object) -> bool | None:
    """Three-valued truth of a condition value."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    raise ExecutionError(f"expected a boolean condition, got {type_label(value)}")


def truthy(value: object) -> bool:
    """True only for a *definite* true condition (WHERE / HAVING / ON)."""
    return truth3(value) is True


@lru_cache(maxsize=256)
def _like_regex(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    for ch in pattern:
        if ch == "%":
            parts.append(".*")
        elif ch == "_":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
    return re.compile("^" + "".join(parts) + "$", re.DOTALL | re.IGNORECASE)


# ------------------------------------------------------------------ evaluation
def eval_expr(expr: object, row: tuple, ctx: object | None) -> object:
    """Evaluate a bound expression against ``row``.

    ``ctx`` supplies access to outer rows and to subquery execution; it may be
    ``None`` (and is ignored) for constant expressions.
    """
    if isinstance(expr, ast.Literal):
        return expr.value
    if isinstance(expr, ColRef):
        return row[expr.index]
    if isinstance(expr, OuterRef):
        if ctx is None:
            raise ExecutionError("outer reference evaluated without context")
        return ctx.outer[expr.level - 1][expr.index]
    if isinstance(expr, BoundSubquery):
        return _eval_subquery(expr, row, ctx)
    if isinstance(expr, ast.Unary):
        value = eval_expr(expr.operand, row, ctx)
        if expr.op == "NOT":
            t = truth3(value)
            return None if t is None else not t
        if expr.op == "-":
            if value is None:
                return None
            num = _as_number(value, "unary -")
            if num == -(2**63):
                return num
            return -num
        if expr.op == "+":
            if value is None:
                return None
            return _as_number(value, "unary +")
        raise ExecutionError(f"unknown unary operator: {expr.op}")
    if isinstance(expr, ast.Binary):
        return _eval_binary(expr, row, ctx)
    if isinstance(expr, ast.IsNull):
        value = eval_expr(expr.expr, row, ctx)
        result = value is None
        return (not result) if expr.negated else result
    if isinstance(expr, ast.Between):
        value = eval_expr(expr.expr, row, ctx)
        low = eval_expr(expr.low, row, ctx)
        high = eval_expr(expr.high, row, ctx)
        if value is None:
            result: bool | None = None
        else:
            ge = None if low is None else _compare(value, low, ">=")
            le = None if high is None else _compare(value, high, "<=")
            result = _and3(ge, le)
        if result is None:
            return None
        return (not result) if expr.negated else result
    if isinstance(expr, ast.InList):
        value = eval_expr(expr.expr, row, ctx)
        if value is None:
            return None
        saw_null = False
        matched = False
        for item in expr.items:
            item_value = eval_expr(item, row, ctx)
            if item_value is None:
                saw_null = True
            elif _compare(value, item_value, "="):
                matched = True
                break
        if matched:
            return not expr.negated
        if saw_null:
            return None
        return expr.negated
    if isinstance(expr, ast.Like):
        value = eval_expr(expr.expr, row, ctx)
        pattern = eval_expr(expr.pattern, row, ctx)
        if value is None or pattern is None:
            return None
        if not isinstance(value, str) or not isinstance(pattern, str):
            raise ExecutionError(f"LIKE expects TEXT operands, got {type_label(value)} and {type_label(pattern)}")
        matched = _like_regex(pattern).match(value) is not None
        return (not matched) if expr.negated else matched
    if isinstance(expr, ast.Func):
        return _eval_scalar_func(expr, row, ctx)
    if isinstance(expr, ast.Case):
        operand = eval_expr(expr.operand, row, ctx) if expr.operand is not None else _NO_OPERAND
        for when, then in expr.whens:
            candidate = eval_expr(when, row, ctx)
            if expr.operand is not None:
                if operand is None or candidate is None:
                    continue
                if _compare(operand, candidate, "="):
                    return eval_expr(then, row, ctx)
            elif truthy(candidate):
                return eval_expr(then, row, ctx)
        if expr.else_ is not None:
            return eval_expr(expr.else_, row, ctx)
        return None
    raise ExecutionError(f"cannot evaluate expression node: {type(expr).__name__}")


_NO_OPERAND = object()


def _and3(a: bool | None, b: bool | None) -> bool | None:
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True


def _or3(a: bool | None, b: bool | None) -> bool | None:
    if a is True or b is True:
        return True
    if a is None or b is None:
        return None
    return False


def _eval_binary(expr: ast.Binary, row: tuple, ctx: object | None) -> object:
    op = expr.op
    if op == "AND":
        left = truth3(eval_expr(expr.left, row, ctx))
        if left is False:
            return False
        right = truth3(eval_expr(expr.right, row, ctx))
        return _and3(left, right)
    if op == "OR":
        left = truth3(eval_expr(expr.left, row, ctx))
        if left is True:
            return True
        right = truth3(eval_expr(expr.right, row, ctx))
        return _or3(left, right)
    left = eval_expr(expr.left, row, ctx)
    right = eval_expr(expr.right, row, ctx)
    if left is None or right is None:
        return None
    if op in ("=", "!=", "<", "<=", ">", ">="):
        return _compare(left, right, op)
    if op == "/":
        num = _as_number(left, "operator /")
        den = _as_number(right, "operator /")
        if den == 0:
            raise ExecutionError("division by zero")
        return num / den
    if op == "%":
        num = _as_number(left, "operator %")
        den = _as_number(right, "operator %")
        if den == 0:
            raise ExecutionError("division by zero")
        return num % den
    a = _as_number(left, f"operator {op}")
    b = _as_number(right, f"operator {op}")
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ExecutionError(f"unknown binary operator: {op}")


def _eval_scalar_func(expr: ast.Func, row: tuple, ctx: object | None) -> object:
    name = expr.name
    if name in AGG_FUNCS:
        raise BinderError(f"aggregate function {name}() is not allowed here")
    if name not in SCALAR_FUNCS:
        raise BinderError(f"no such function: {name}")
    args = [eval_expr(a, row, ctx) for a in expr.args]

    def need(count: int, or_more: bool = False) -> None:
        if or_more:
            if len(args) < count:
                raise ExecutionError(f"{name}() expects at least {count} argument(s), got {len(args)}")
        elif len(args) != count:
            raise ExecutionError(f"{name}() expects {count} argument(s), got {len(args)}")

    if name == "coalesce":
        if not args:
            raise ExecutionError("coalesce() expects at least 1 argument")
        for value in args:
            if value is not None:
                return value
        return None
    if name == "ifnull":
        need(2)
        return args[0] if args[0] is not None else args[1]
    if name == "nullif":
        need(2)
        a, b = args
        if a is None:
            return None
        if b is not None and _compare(a, b, "="):
            return None
        return a
    if name in ("lower", "upper", "length", "trim", "ltrim", "rtrim"):
        need(1)
        value = args[0]
        if value is None:
            return None
        if not isinstance(value, str):
            raise ExecutionError(f"{name}() expects TEXT, got {type_label(value)}")
        if name == "lower":
            return value.lower()
        if name == "upper":
            return value.upper()
        if name == "length":
            return len(value)
        if name == "trim":
            return value.strip()
        if name == "ltrim":
            return value.lstrip()
        return value.rstrip()
    if name == "abs":
        need(1)
        value = args[0]
        if value is None:
            return None
        return abs(_as_number(value, "abs()"))
    if name == "round":
        if len(args) not in (1, 2):
            raise ExecutionError(f"round() expects 1 or 2 arguments, got {len(args)}")
        value = args[0]
        if value is None:
            return None
        num = _as_number(value, "round()")
        digits = 0
        if len(args) == 2:
            if args[1] is None:
                return None
            digits = int(_as_number(args[1], "round()"))
        if digits == 0:
            return float(int(num + 0.5) if num >= 0 else int(num - 0.5))
        factor = 10**digits
        return (int(num * factor + 0.5) if num >= 0 else int(num * factor - 0.5)) / factor
    if name in ("substr", "substring"):
        if len(args) not in (2, 3):
            raise ExecutionError(f"{name}() expects 2 or 3 arguments, got {len(args)}")
        value = args[0]
        if value is None:
            return None
        if not isinstance(value, str):
            raise ExecutionError(f"{name}() expects TEXT, got {type_label(value)}")
        if args[1] is None:
            return None
        start = int(_as_number(args[1], f"{name}()"))
        length = None
        if len(args) == 3:
            if args[2] is None:
                return None
            length = int(_as_number(args[2], f"{name}()"))
            if length < 0:
                raise ExecutionError(f"{name}() length must not be negative")
        index = start - 1 if start > 0 else (len(value) + start if start < 0 else -1)
        if start == 0:
            index = 0
            if length is not None:
                length = max(0, length - 1)
        if index < 0:
            index = 0
        if length is None:
            return value[index:]
        return value[index : index + length]
    if name == "typeof":
        need(1)
        return type_label(args[0])
    if name == "concat":
        return "".join("" if a is None else str(a) for a in args)
    if name == "mod":
        need(2)
        a = args[0]
        b = args[1]
        if a is None or b is None:
            return None
        num = _as_number(a, "mod()")
        den = _as_number(b, "mod()")
        if den == 0:
            raise ExecutionError("division by zero")
        return num % den
    raise BinderError(f"no such function: {name}")


def _eval_subquery(sq: BoundSubquery, row: tuple, ctx: object | None) -> object:
    if ctx is None:
        raise ExecutionError("subquery evaluated without context")
    if not sq.correlated:
        if sq.cache is None:
            sq.cache = ctx.run(sq.plan, ())
        rows = sq.cache
    else:
        rows = ctx.run(sq.plan, row)
    if sq.kind == "scalar":
        if not rows:
            return None
        if len(rows) > 1:
            raise ExecutionError("scalar subquery returned more than one row")
        return rows[0][0]
    if sq.kind == "exists":
        result = bool(rows)
        return (not result) if sq.negated else result
    if sq.kind == "in":
        assert sq.lhs is not None
        value = eval_expr(sq.lhs, row, ctx)
        if value is None:
            return None
        saw_null = False
        matched = False
        for r in rows:
            item = r[0]
            if item is None:
                saw_null = True
            elif _compare(value, item, "="):
                matched = True
                break
        if matched:
            return not sq.negated
        if saw_null:
            return None
        return sq.negated
    raise ExecutionError(f"unknown subquery kind: {sq.kind}")


def fold_constants_expr(expr: object) -> object:
    """Fold constant sub-expressions to literals (bottom-up)."""

    def fold(node: object) -> object:
        if isinstance(node, ast.Literal):
            return node
        if isinstance(node, (ColRef, OuterRef, BoundSubquery)):
            return node
        if isinstance(node, ast.Unary):
            child = fold(node.operand)
            new = ast.Unary(node.op, child)
            return _try_fold(new)
        if isinstance(node, ast.Binary):
            new = ast.Binary(node.op, fold(node.left), fold(node.right))
            return _try_fold(new)
        if isinstance(node, ast.IsNull):
            new = ast.IsNull(fold(node.expr), node.negated)
            return _try_fold(new)
        if isinstance(node, ast.Between):
            new = ast.Between(fold(node.expr), fold(node.low), fold(node.high), node.negated)
            return _try_fold(new)
        if isinstance(node, ast.InList):
            new = ast.InList(fold(node.expr), [fold(i) for i in node.items], node.negated)
            return _try_fold(new)
        if isinstance(node, ast.Like):
            new = ast.Like(fold(node.expr), fold(node.pattern), node.negated)
            return _try_fold(new)
        if isinstance(node, ast.Func):
            new = ast.Func(node.name, [fold(a) for a in node.args], node.distinct, node.star)
            return _try_fold(new)
        if isinstance(node, ast.Case):
            new = ast.Case(
                fold(node.operand) if node.operand is not None else None,
                [(fold(w), fold(t)) for w, t in node.whens],
                fold(node.else_) if node.else_ is not None else None,
            )
            return _try_fold(new)
        return node

    return fold(expr)


def _try_fold(node: object) -> object:
    if isinstance(node, ast.Literal):
        return node
    if is_constant_expr(node) and not isinstance(node, (ast.Subquery, ast.Exists)):
        try:
            value = eval_expr(node, (), None)
        except (QuarryError, ArithmeticError, ValueError):
            return node
        return ast.Literal(value)
    return node
