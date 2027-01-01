"""Volcano-model execution operators for quarry plans."""

from __future__ import annotations

import time
from typing import Iterator

from . import ast_nodes as ast
from .errors import ExecutionError
from .expr import _compare, eval_expr, truthy, type_label
from .planner import (
    Aggregate,
    Distinct,
    Filter,
    HashJoin,
    IndexScan,
    Join,
    Limit,
    Plan,
    Project,
    Scan,
    SetOp,
    Sort,
    SubqueryScan,
    Values,
)
from .storage.btree import BTree
from .storage.heap import HeapFile, unpack_rid
from .storage.keytree import KeyTree
from .values import decode_row

Row = tuple


class ExecContext:
    """Runtime context handed to every operator and expression evaluation."""

    def __init__(self, db, outer: tuple = (), stats: dict | None = None) -> None:
        self.db = db
        self.outer = outer  # outer rows, index 0 = nearest enclosing query
        self.stats = stats

    def run(self, plan: Plan, row: tuple) -> list[Row]:
        """Execute a subquery plan with ``row`` as its immediate outer row."""
        sub = ExecContext(self.db, (row,) + self.outer, None)
        return list(execute(plan, sub))


def execute(plan: Plan, ctx: ExecContext) -> Iterator[Row]:
    if ctx.stats is not None:
        return _traced_execute(plan, ctx)
    return _execute(plan, ctx)


def _traced_execute(plan: Plan, ctx: ExecContext) -> Iterator[Row]:
    start = time.perf_counter()
    rows = 0
    inner = _execute(plan, ctx)
    try:
        for row in inner:
            rows += 1
            yield row
    finally:
        ctx.stats[id(plan)] = (rows, time.perf_counter() - start)


def _execute(plan: Plan, ctx: ExecContext) -> Iterator[Row]:
    if isinstance(plan, IndexScan):
        return _index_scan(plan, ctx)
    if isinstance(plan, Scan):
        return _scan(plan, ctx)
    if isinstance(plan, Values):
        return iter(plan.rows)
    if isinstance(plan, Filter):
        return _filter(plan, ctx)
    if isinstance(plan, Project):
        return _project(plan, ctx)
    if isinstance(plan, HashJoin):
        return _hash_join(plan, ctx)
    if isinstance(plan, Join):
        return _nested_loop_join(plan, ctx)
    if isinstance(plan, Aggregate):
        return _aggregate(plan, ctx)
    if isinstance(plan, Sort):
        return _sort(plan, ctx)
    if isinstance(plan, Limit):
        return _limit(plan, ctx)
    if isinstance(plan, Distinct):
        return _distinct(plan, ctx)
    if isinstance(plan, SetOp):
        return _setop(plan, ctx)
    if isinstance(plan, SubqueryScan):
        return execute(plan.child, ctx)
    raise ExecutionError(f"cannot execute plan node: {type(plan).__name__}")


# ------------------------------------------------------------------- scans
def _scan(plan: Scan, ctx: ExecContext) -> Iterator[Row]:
    table = plan.table
    types = table.types
    heap = HeapFile(ctx.db.store, table.first_page, table.last_page)
    for _rid, data in heap.scan():
        yield decode_row(data, types)


def _index_scan(plan: IndexScan, ctx: ExecContext) -> Iterator[Row]:
    table = plan.table
    types = table.types
    heap = HeapFile(ctx.db.store, table.first_page, table.last_page)
    if plan.index.kind == "int":
        tree = BTree(ctx.db.store, plan.index.root)
        entries = tree.iter_range(plan.lo, plan.hi, plan.lo_inc, plan.hi_inc)
    else:
        key_tree = KeyTree(ctx.db.store, plan.index.root)
        entries = key_tree.iter_range(plan.key_lo, plan.key_hi, plan.lo_inc, plan.hi_inc)
    for _key, rid_code in entries:
        data = heap.get(unpack_rid(rid_code))
        if data is not None:
            yield decode_row(data, types)


# ------------------------------------------------------------------ filters
def _filter(plan: Filter, ctx: ExecContext) -> Iterator[Row]:
    cond = plan.cond
    for row in execute(plan.child, ctx):
        if truthy(eval_expr(cond, row, ctx)):
            yield row


def _project(plan: Project, ctx: ExecContext) -> Iterator[Row]:
    exprs = plan.exprs
    for row in execute(plan.child, ctx):
        yield tuple(eval_expr(e, row, ctx) for e in exprs)


# -------------------------------------------------------------------- joins
def _hash_join(plan: HashJoin, ctx: ExecContext) -> Iterator[Row]:
    if plan.build_left:
        build_plan, probe_plan = plan.left, plan.right
        build_keys, probe_keys = plan.left_keys, plan.right_keys
    else:
        build_plan, probe_plan = plan.right, plan.left
        build_keys, probe_keys = plan.right_keys, plan.left_keys
    right_width = len(plan.right.types)
    residual = plan.residual
    table: dict[tuple, list[Row]] = {}
    for brow in execute(build_plan, ctx):
        key = tuple(eval_expr(k, brow, ctx) for k in build_keys)
        if any(v is None for v in key):
            continue
        table.setdefault(key, []).append(brow)
    for prow in execute(probe_plan, ctx):
        key = tuple(eval_expr(k, prow, ctx) for k in probe_keys)
        matched = False
        if not any(v is None for v in key):
            for brow in table.get(key, ()):
                joined = (brow + prow) if plan.build_left else (prow + brow)
                if residual is not None and not truthy(eval_expr(residual, joined, ctx)):
                    continue
                matched = True
                yield joined
        if plan.kind == "LEFT" and not matched:
            # LEFT join always probes from the left and builds from the right
            yield prow + (None,) * right_width


def _nested_loop_join(plan: Join, ctx: ExecContext) -> Iterator[Row]:
    right_width = len(plan.right.types)
    on = plan.on
    for lrow in execute(plan.left, ctx):
        matched = False
        for rrow in execute(plan.right, ctx):
            joined = lrow + rrow
            if on is None or truthy(eval_expr(on, joined, ctx)):
                matched = True
                yield joined
        if plan.kind == "LEFT" and not matched:
            yield lrow + (None,) * right_width


# ---------------------------------------------------------------- aggregate
class _Accumulator:
    __slots__ = ("func", "distinct", "star", "count", "total", "has_number", "seen", "has", "value")

    def __init__(self, func: str, distinct: bool, star: bool) -> None:
        self.func = func
        self.distinct = distinct
        self.star = star
        self.count = 0
        self.total: int | float = 0
        self.has_number = False
        self.seen: set | None = set() if distinct else None
        self.has = False
        self.value: object = None

    def add(self, value: object) -> None:
        if self.star:
            self.count += 1
            return
        if value is None:
            return
        if self.seen is not None:
            if value in self.seen:
                return
            self.seen.add(value)
        if self.func == "count":
            self.count += 1
        elif self.func in ("sum", "avg"):
            num = _as_number(value, f"{self.func}()")
            self.total += num
            self.count += 1
            self.has_number = True
        else:  # min / max
            if not self.has:
                self.value = value
                self.has = True
            else:
                op = "<" if self.func == "min" else ">"
                if _compare(value, self.value, op):
                    self.value = value

    def result(self) -> object:
        if self.func == "count":
            return self.count
        if self.func == "sum":
            return self.total if self.has_number else None
        if self.func == "avg":
            return (self.total / self.count) if self.count else None
        return self.value if self.has else None


def _as_number(value: object, what: str) -> int | float:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    raise ExecutionError(f"{what} expects numbers, got {type_label(value)}")


def _aggregate(plan: Aggregate, ctx: ExecContext) -> Iterator[Row]:
    group_exprs = plan.group_exprs
    specs = plan.aggs
    groups: dict[tuple, list[_Accumulator]] = {}
    for row in execute(plan.child, ctx):
        key = tuple(eval_expr(g, row, ctx) for g in group_exprs)
        accs = groups.get(key)
        if accs is None:
            accs = [_Accumulator(s.func, s.distinct, s.star) for s in specs]
            groups[key] = accs
        for acc, spec in zip(accs, specs):
            acc.add(eval_expr(spec.arg, row, ctx) if spec.arg is not None else None)
    if not groups and not group_exprs:
        groups[()] = [_Accumulator(s.func, s.distinct, s.star) for s in specs]
    for key, accs in groups.items():
        yield key + tuple(acc.result() for acc in accs)


# ------------------------------------------------------------------- sorting
def _sort_key(value: object) -> tuple:
    return (value is None, value)


def _sort(plan: Sort, ctx: ExecContext) -> Iterator[Row]:
    rows = list(execute(plan.child, ctx))
    try:
        for expr, desc in reversed(plan.keys):
            rows.sort(key=lambda r, e=expr: _sort_key(eval_expr(e, r, ctx)), reverse=desc)
    except TypeError:
        raise ExecutionError("ORDER BY values are not comparable") from None
    return iter(rows)


def _limit(plan: Limit, ctx: ExecContext) -> Iterator[Row]:
    offset = plan.offset
    limit = plan.limit
    for index, row in enumerate(execute(plan.child, ctx)):
        if index < offset:
            continue
        if limit is not None and index >= offset + limit:
            break
        yield row


def _distinct(plan: Distinct, ctx: ExecContext) -> Iterator[Row]:
    seen: set[tuple] = set()
    for row in execute(plan.child, ctx):
        if row not in seen:
            seen.add(row)
            yield row


def _setop(plan: SetOp, ctx: ExecContext) -> Iterator[Row]:
    seen: set[tuple] = set()
    for row in execute(plan.left, ctx):
        if plan.all:
            yield row
        elif row not in seen:
            seen.add(row)
            yield row
    for row in execute(plan.right, ctx):
        if plan.all:
            yield row
        elif row not in seen:
            seen.add(row)
            yield row
