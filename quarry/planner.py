"""Planner: bind AST to an executable plan, optimize it, choose access paths.

The pipeline for a SELECT is::

    AST --bind--> bound logical plan --optimize--> plan with pushed predicates
        --to_physical--> plan with HashJoin / IndexScan --execute--> rows

All expressions in a bound plan use :class:`~quarry.expr.ColRef` indices into
the output row of the child operator.  Plan nodes carry ``labels`` and
``types`` describing their output columns.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from . import ast_nodes as ast
from .catalog import Catalog, IndexDef, TableDef
from .errors import BinderError, TypeMismatch
from .expr import (
    AGG_FUNCS,
    SCALAR_FUNCS,
    AGG_FUNCS as _AGG,
    BoundSubquery,
    ColRef,
    OuterRef,
    combine_and,
    expr_nodes,
    fold_constants_expr,
    format_expr,
    has_subquery,
    is_constant_expr,
    ref_indices,
    remap_expr,
    split_and,
)
from .values import coerce, encode_key, encode_key_value


# ===================================================================== scopes
@dataclass
class ScopeCol:
    alias: str
    name: str
    index: int
    type: str | None


@dataclass
class Scope:
    cols: list[ScopeCol]


# ====================================================================== plans
@dataclass
class Plan:
    labels: list[str]
    types: list[str | None]


@dataclass
class Scan(Plan):
    table: TableDef = None  # type: ignore[assignment]
    alias: str = ""


@dataclass
class IndexScan(Plan):
    table: TableDef = None  # type: ignore[assignment]
    alias: str = ""
    index: IndexDef = None  # type: ignore[assignment]
    lo: int | None = None
    hi: int | None = None
    lo_inc: bool = True
    hi_inc: bool = True
    key_lo: bytes | None = None
    key_hi: bytes | None = None
    lo_desc: str | None = None
    hi_desc: str | None = None


@dataclass
class Values(Plan):
    rows: list = None  # type: ignore[assignment]


@dataclass
class Filter(Plan):
    child: Plan = None  # type: ignore[assignment]
    cond: object = None


@dataclass
class Project(Plan):
    child: Plan = None  # type: ignore[assignment]
    exprs: list = None  # type: ignore[assignment]


@dataclass
class Join(Plan):
    kind: str = "INNER"
    left: Plan = None  # type: ignore[assignment]
    right: Plan = None  # type: ignore[assignment]
    on: object = None


@dataclass
class HashJoin(Plan):
    kind: str = "INNER"
    left: Plan = None  # type: ignore[assignment]
    right: Plan = None  # type: ignore[assignment]
    left_keys: list = None  # type: ignore[assignment]
    right_keys: list = None  # type: ignore[assignment]
    residual: object = None
    build_left: bool = False


@dataclass
class AggSpec:
    func: str
    arg: object | None
    distinct: bool
    star: bool


@dataclass
class Aggregate(Plan):
    child: Plan = None  # type: ignore[assignment]
    group_exprs: list = None  # type: ignore[assignment]
    aggs: list = None  # type: ignore[assignment]


@dataclass
class Sort(Plan):
    child: Plan = None  # type: ignore[assignment]
    keys: list = None  # type: ignore[assignment]  # list[(expr, desc)]


@dataclass
class Limit(Plan):
    child: Plan = None  # type: ignore[assignment]
    limit: int | None = None
    offset: int = 0


@dataclass
class Distinct(Plan):
    child: Plan = None  # type: ignore[assignment]


@dataclass
class SetOp(Plan):
    op: str = "UNION"
    all: bool = False
    left: Plan = None  # type: ignore[assignment]
    right: Plan = None  # type: ignore[assignment]


@dataclass
class SubqueryScan(Plan):
    child: Plan = None  # type: ignore[assignment]
    alias: str = ""


# ================================================================= plan utils
_BINARY_PLANS = (Join, HashJoin, SetOp)


def plan_children(plan: Plan) -> list[Plan]:
    if isinstance(plan, _BINARY_PLANS):
        return [plan.left, plan.right]
    if isinstance(plan, (Filter, Project, SubqueryScan, Aggregate, Sort, Limit, Distinct)):
        return [plan.child]
    return []


def plan_exprs(plan: Plan) -> list[object]:
    if isinstance(plan, Filter):
        return [plan.cond]
    if isinstance(plan, Project):
        return list(plan.exprs)
    if isinstance(plan, Join):
        return [plan.on] if plan.on is not None else []
    if isinstance(plan, HashJoin):
        out: list[object] = list(plan.left_keys) + list(plan.right_keys)
        if plan.residual is not None:
            out.append(plan.residual)
        return out
    if isinstance(plan, Aggregate):
        out = list(plan.group_exprs)
        out.extend(spec.arg for spec in plan.aggs if spec.arg is not None)
        return out
    if isinstance(plan, Sort):
        return [expr for expr, _ in plan.keys]
    return []


def with_children(plan: Plan, children: list[Plan]) -> Plan:
    if not children:
        return plan
    if isinstance(plan, _BINARY_PLANS):
        return replace(plan, left=children[0], right=children[1])
    return replace(plan, child=children[0])


def _expr_uses_outer(expr: object, level: int) -> bool:
    for node in expr_nodes(expr):
        if isinstance(node, OuterRef) and node.level == level:
            return True
        if isinstance(node, BoundSubquery) and plan_uses_outer(node.plan, level + 1):
            return True
    return False


def plan_uses_outer(plan: Plan, level: int) -> bool:
    """True if any expression in ``plan`` references a row ``level`` above it."""
    for e in plan_exprs(plan):
        if _expr_uses_outer(e, level):
            return True
    return any(plan_uses_outer(ch, level) for ch in plan_children(plan))


def _structural_key(expr: object) -> str:
    if isinstance(expr, ast.Literal):
        return f"L({type(expr.value).__name__}:{expr.value!r})"
    if isinstance(expr, ColRef):
        return f"C({expr.index})"
    if isinstance(expr, OuterRef):
        return f"O({expr.level},{expr.index})"
    if isinstance(expr, BoundSubquery):
        return f"Q({id(expr)})"
    if isinstance(expr, ast.Unary):
        return f"U({expr.op},{_structural_key(expr.operand)})"
    if isinstance(expr, ast.Binary):
        return f"B({expr.op},{_structural_key(expr.left)},{_structural_key(expr.right)})"
    if isinstance(expr, ast.IsNull):
        return f"N({int(expr.negated)},{_structural_key(expr.expr)})"
    if isinstance(expr, ast.Between):
        return f"T({int(expr.negated)},{_structural_key(expr.expr)},{_structural_key(expr.low)},{_structural_key(expr.high)})"
    if isinstance(expr, ast.InList):
        return f"I({int(expr.negated)},{_structural_key(expr.expr)},{','.join(_structural_key(i) for i in expr.items)})"
    if isinstance(expr, ast.Like):
        return f"K({int(expr.negated)},{_structural_key(expr.expr)},{_structural_key(expr.pattern)})"
    if isinstance(expr, ast.Func):
        return f"F({expr.name},{int(expr.distinct)},{int(expr.star)},{','.join(_structural_key(a) for a in expr.args)})"
    if isinstance(expr, ast.Case):
        parts = [_structural_key(expr.operand) if expr.operand is not None else "_"]
        parts += [f"{_structural_key(w)}>{_structural_key(t)}" for w, t in expr.whens]
        parts.append(_structural_key(expr.else_) if expr.else_ is not None else "_")
        return f"A({';'.join(parts)})"
    return repr(expr)


def _map_ast_children(node: object, fn) -> object:
    """Rebuild an AST/bound expression with ``fn`` applied to direct children."""
    if isinstance(node, ast.Unary):
        return ast.Unary(node.op, fn(node.operand))
    if isinstance(node, ast.Binary):
        return ast.Binary(node.op, fn(node.left), fn(node.right))
    if isinstance(node, ast.IsNull):
        return ast.IsNull(fn(node.expr), node.negated)
    if isinstance(node, ast.Between):
        return ast.Between(fn(node.expr), fn(node.low), fn(node.high), node.negated)
    if isinstance(node, ast.InList):
        return ast.InList(fn(node.expr), [fn(i) for i in node.items], node.negated)
    if isinstance(node, ast.Like):
        return ast.Like(fn(node.expr), fn(node.pattern), node.negated)
    if isinstance(node, ast.Func):
        return ast.Func(node.name, [fn(a) for a in node.args], node.distinct, node.star)
    if isinstance(node, ast.Case):
        return ast.Case(
            fn(node.operand) if node.operand is not None else None,
            [(fn(w), fn(t)) for w, t in node.whens],
            fn(node.else_) if node.else_ is not None else None,
        )
    return node


def _ast_has_agg(node: object) -> bool:
    """Does the AST expression contain an aggregate call (not entering subqueries)?"""
    if node is None:
        return False
    if isinstance(node, ast.Func):
        if node.name in AGG_FUNCS:
            return True
        return any(_ast_has_agg(a) for a in node.args)
    if isinstance(node, ast.Unary):
        return _ast_has_agg(node.operand)
    if isinstance(node, ast.Binary):
        return _ast_has_agg(node.left) or _ast_has_agg(node.right)
    if isinstance(node, ast.IsNull):
        return _ast_has_agg(node.expr)
    if isinstance(node, ast.Between):
        return _ast_has_agg(node.expr) or _ast_has_agg(node.low) or _ast_has_agg(node.high)
    if isinstance(node, ast.InList):
        return _ast_has_agg(node.expr) or any(_ast_has_agg(i) for i in node.items)
    if isinstance(node, ast.Like):
        return _ast_has_agg(node.expr) or _ast_has_agg(node.pattern)
    if isinstance(node, ast.Case):
        return (
            _ast_has_agg(node.operand)
            or any(_ast_has_agg(w) or _ast_has_agg(t) for w, t in node.whens)
            or _ast_has_agg(node.else_)
        )
    return False


# ===================================================================== binder
class Binder:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        #: ``WITH`` query name -> its finished plan, visible to the query being bound
        self.cte_plans: dict[str, Plan] = {}

    # ------------------------------------------------------------------ query
    def bind_query(self, stmt: object, outer_scopes: tuple = ()) -> Plan:
        if isinstance(stmt, ast.Select):
            return self.bind_select(stmt, outer_scopes)
        if isinstance(stmt, ast.With):
            return self.bind_with(stmt, outer_scopes)
        if isinstance(stmt, ast.Union):
            left = self.bind_query(stmt.left, outer_scopes)
            right = self.bind_query(stmt.right, outer_scopes)
            if len(left.labels) != len(right.labels):
                raise BinderError("each UNION query must have the same number of columns")
            plan: Plan = SetOp(labels=list(left.labels), types=list(left.types), op="UNION", all=stmt.all, left=left, right=right)
            if stmt.order_by or stmt.limit is not None or stmt.offset is not None:
                plan = self._bind_compound_tail(plan, stmt)
            return plan
        raise BinderError("unsupported query expression")

    def bind_with(self, stmt: ast.With, outer_scopes: tuple) -> Plan:
        """Bind a ``WITH`` query: each CTE is bound in order so it can use the ones before it."""
        saved = dict(self.cte_plans)
        seen: set[str] = set()
        try:
            for cte in stmt.ctes:
                if cte.name in seen:
                    raise BinderError(f"WITH query name {cte.name!r} specified more than once")
                seen.add(cte.name)
                logical = self.bind_query(cte.select, outer_scopes)
                self.cte_plans[cte.name] = self._finish(logical)
            return self.bind_query(stmt.query, outer_scopes)
        finally:
            self.cte_plans = saved

    def _bind_compound_tail(self, plan: Plan, stmt: ast.Union) -> Plan:
        labels = plan.labels
        keys: list[tuple[object, bool]] = []
        for order in stmt.order_by:
            o = order.expr
            idx: int | None = None
            if isinstance(o, ast.Literal) and isinstance(o.value, int) and not isinstance(o.value, bool):
                if 1 <= o.value <= len(labels):
                    idx = o.value - 1
                else:
                    raise BinderError(f"ORDER BY position {o.value} is not in the select list")
            elif isinstance(o, ast.Column) and o.table is None and labels.count(o.name) == 1:
                idx = labels.index(o.name)
            if idx is None:
                raise BinderError("ORDER BY on a UNION result must use output column names or positions")
            keys.append((ColRef(idx, labels[idx]), order.desc))
        if keys:
            plan = Sort(labels=plan.labels, types=plan.types, child=plan, keys=keys)
        limit = self._const_limit(stmt.limit, "LIMIT")
        offset = self._const_limit(stmt.offset, "OFFSET")
        if limit is not None or offset:
            plan = Limit(labels=plan.labels, types=plan.types, child=plan, limit=limit, offset=offset or 0)
        return plan

    def _finish(self, logical: Plan) -> Plan:
        return to_physical(optimize(logical))

    # ------------------------------------------------------------------ FROM
    def bind_from(self, node: object, outer_scopes: tuple) -> tuple[Plan, Scope]:
        if isinstance(node, ast.TableRef):
            cte_plan = self.cte_plans.get(node.name)
            if cte_plan is not None:
                return self._cte_source(node.name, cte_plan, node.alias)
            table = self.catalog.table(node.name)
            alias = node.alias or table.name
            labels = [f"{alias}.{c.name}" for c in table.columns]
            types = [c.type for c in table.columns]
            plan = Scan(labels=labels, types=types, table=table, alias=alias)
            scope = Scope([ScopeCol(alias, c.name, i, c.type) for i, c in enumerate(table.columns)])
            return plan, scope
        if isinstance(node, ast.SubquerySource):
            inner = self.bind_query(node.select, ())
            inner_phys = self._finish(inner)
            alias = node.alias
            labels = [f"{alias}.{name}" for name in inner_phys.labels]
            plan = SubqueryScan(labels=labels, types=list(inner_phys.types), child=inner_phys, alias=alias)
            scope = Scope([ScopeCol(alias, inner_phys.labels[i], i, inner_phys.types[i]) for i in range(len(inner_phys.labels))])
            return plan, scope
        if isinstance(node, ast.JoinSource):
            left, lscope = self.bind_from(node.left, outer_scopes)
            right, rscope = self.bind_from(node.right, outer_scopes)
            offset = len(lscope.cols)
            merged = Scope(lscope.cols + [ScopeCol(c.alias, c.name, c.index + offset, c.type) for c in rscope.cols])
            on = None
            if node.on is not None:
                if node.kind == "CROSS":
                    raise BinderError("CROSS JOIN cannot have an ON clause")
                on = self.bind_expr(node.on, merged, outer_scopes)
            labels = [f"{c.alias}.{c.name}" for c in merged.cols]
            types = [c.type for c in merged.cols]
            plan = Join(labels=labels, types=types, kind=node.kind, left=left, right=right, on=on)
            return plan, merged
        raise BinderError("unsupported FROM item")

    def _cte_source(self, name: str, plan: Plan, alias: str | None) -> tuple[Plan, Scope]:
        """Expose an already-bound ``WITH`` query as a FROM item."""
        alias = alias or name
        labels = [f"{alias}.{label}" for label in plan.labels]
        source = SubqueryScan(labels=labels, types=list(plan.types), child=plan, alias=alias)
        scope = Scope([ScopeCol(alias, plan.labels[i], i, plan.types[i]) for i in range(len(plan.labels))])
        return source, scope

    # ------------------------------------------------------------ expressions
    def bind_expr(self, node: object, scope: Scope, outer_scopes: tuple) -> object:
        if isinstance(node, ast.Literal):
            return node
        if isinstance(node, ast.Column):
            return self.resolve_column(node, scope, outer_scopes)
        if isinstance(node, ast.Star):
            raise BinderError("'*' is only allowed in the select list or in COUNT(*)")
        if isinstance(node, ast.Unary):
            return ast.Unary(node.op, self.bind_expr(node.operand, scope, outer_scopes))
        if isinstance(node, ast.Binary):
            return ast.Binary(node.op, self.bind_expr(node.left, scope, outer_scopes), self.bind_expr(node.right, scope, outer_scopes))
        if isinstance(node, ast.IsNull):
            return ast.IsNull(self.bind_expr(node.expr, scope, outer_scopes), node.negated)
        if isinstance(node, ast.Between):
            return ast.Between(
                self.bind_expr(node.expr, scope, outer_scopes),
                self.bind_expr(node.low, scope, outer_scopes),
                self.bind_expr(node.high, scope, outer_scopes),
                node.negated,
            )
        if isinstance(node, ast.InList):
            return ast.InList(
                self.bind_expr(node.expr, scope, outer_scopes),
                [self.bind_expr(i, scope, outer_scopes) for i in node.items],
                node.negated,
            )
        if isinstance(node, ast.Like):
            return ast.Like(self.bind_expr(node.expr, scope, outer_scopes), self.bind_expr(node.pattern, scope, outer_scopes), node.negated)
        if isinstance(node, ast.InSubquery):
            lhs = self.bind_expr(node.expr, scope, outer_scopes)
            sub = self._bind_subquery(node.select, scope, outer_scopes, expected_columns=1, what="IN subquery")
            return BoundSubquery(kind="in", plan=sub, lhs=lhs, negated=node.negated, correlated=plan_uses_outer(sub, 1))
        if isinstance(node, ast.Subquery):
            sub = self._bind_subquery(node.select, scope, outer_scopes, expected_columns=1, what="scalar subquery")
            return BoundSubquery(kind="scalar", plan=sub, correlated=plan_uses_outer(sub, 1))
        if isinstance(node, ast.Exists):
            sub = self._bind_subquery(node.select, scope, outer_scopes, expected_columns=None, what="EXISTS subquery")
            return BoundSubquery(kind="exists", plan=sub, negated=node.negated, correlated=plan_uses_outer(sub, 1))
        if isinstance(node, ast.Func):
            if node.name in AGG_FUNCS:
                raise BinderError(f"aggregate function {node.name}() is not allowed here")
            if node.name not in SCALAR_FUNCS:
                raise BinderError(f"no such function: {node.name}")
            if node.star:
                raise BinderError(f"{node.name}(*) is not valid")
            if node.distinct:
                raise BinderError("DISTINCT is only supported in aggregate functions")
            return ast.Func(node.name, [self.bind_expr(a, scope, outer_scopes) for a in node.args])
        if isinstance(node, ast.Case):
            return ast.Case(
                self.bind_expr(node.operand, scope, outer_scopes) if node.operand is not None else None,
                [(self.bind_expr(w, scope, outer_scopes), self.bind_expr(t, scope, outer_scopes)) for w, t in node.whens],
                self.bind_expr(node.else_, scope, outer_scopes) if node.else_ is not None else None,
            )
        raise BinderError(f"unsupported expression: {type(node).__name__}")

    def resolve_column(self, col: ast.Column, scope: Scope, outer_scopes: tuple) -> object:
        matches = [c for c in scope.cols if c.name == col.name and (col.table is None or c.alias == col.table)]
        if len(matches) == 1:
            c = matches[0]
            return ColRef(index=c.index, name=c.name, type=c.type, table=c.alias)
        if len(matches) > 1:
            raise BinderError(f"ambiguous column: {col.label()}")
        for level, oscope in enumerate(outer_scopes, start=1):
            outer_matches = [c for c in oscope.cols if c.name == col.name and (col.table is None or c.alias == col.table)]
            if len(outer_matches) == 1:
                c = outer_matches[0]
                return OuterRef(level=level, index=c.index, name=c.name, type=c.type, table=c.alias)
            if len(outer_matches) > 1:
                raise BinderError(f"ambiguous column: {col.label()}")
        raise BinderError(f"no such column: {col.label()}")

    def _bind_subquery(self, select: object, scope: Scope, outer_scopes: tuple, expected_columns: int | None, what: str) -> Plan:
        sub_outer = (scope,) + tuple(outer_scopes)
        logical = self.bind_query(select, sub_outer)
        if expected_columns is not None and len(logical.labels) != expected_columns:
            raise BinderError(f"{what} must return exactly {expected_columns} column(s)")
        return self._finish(logical)

    # ---------------------------------------------------------------- SELECT
    def bind_select(self, sel: ast.Select, outer_scopes: tuple) -> Plan:
        if sel.source is None:
            source = Values(labels=[], types=[], rows=[()])
            scope = Scope([])
        else:
            source, scope = self.bind_from(sel.source, outer_scopes)
        where = self.bind_expr(sel.where, scope, outer_scopes) if sel.where is not None else None

        is_agg = bool(sel.group_by) or self._select_has_aggregate(sel)

        # functions that bind expressions in the domain "above" WHERE (post-aggregate
        # for aggregate queries, source rows otherwise)
        if is_agg:
            g = len(sel.group_by)
            group_bound: list[object] = []
            group_labels: list[str] = []
            group_types: list[str | None] = []
            group_keys: dict[str, int] = {}
            for gexpr in sel.group_by:
                gb = fold_constants_expr(self.bind_expr(gexpr, scope, outer_scopes))
                key = _structural_key(gb)
                group_bound.append(gb)
                group_keys.setdefault(key, len(group_bound) - 1)
                if isinstance(gexpr, ast.Column):
                    group_labels.append(gexpr.name)
                else:
                    group_labels.append(format_expr(gb))
                group_types.append(getattr(gb, "type", None))
            aggs: list[AggSpec] = []
            agg_keys: dict[str, int] = {}
            agg_labels: list[str] = []
            agg_types: list[str | None] = []

            def register_agg(fnode: ast.Func) -> ColRef:
                if fnode.star:
                    if fnode.name != "count":
                        raise BinderError(f"{fnode.name}(*) is not supported")
                    spec = AggSpec("count", None, False, True)
                    label = "count(*)"
                    rtype = "INT"
                else:
                    if len(fnode.args) != 1:
                        raise BinderError(f"{fnode.name}() takes exactly one argument")
                    argb = self.bind_expr(fnode.args[0], scope, outer_scopes)
                    spec = AggSpec(fnode.name, argb, fnode.distinct, False)
                    label = f"{fnode.name}({'DISTINCT ' if fnode.distinct else ''}{format_expr(fnode.args[0])})"
                    if fnode.name == "count":
                        rtype = "INT"
                    elif fnode.name == "avg":
                        rtype = "REAL"
                    else:
                        rtype = getattr(argb, "type", None)
                key = _structural_key(spec.arg) if not spec.star else "*"
                key = f"{spec.func}|{int(spec.distinct)}|{key}"
                if key in agg_keys:
                    idx = agg_keys[key]
                    return ColRef(index=g + idx, name=agg_labels[idx], type=agg_types[idx])
                idx = len(aggs)
                aggs.append(spec)
                agg_keys[key] = idx
                agg_labels.append(label)
                agg_types.append(rtype)
                return ColRef(index=g + idx, name=label, type=rtype)

            def post_bind(node: object) -> object:
                if node is None:
                    return None
                if not _ast_has_agg(node):
                    bound = None
                    try:
                        bound = self.bind_expr(node, scope, outer_scopes)
                    except BinderError:
                        bound = None
                    if bound is not None:
                        key = _structural_key(bound)
                        if key in group_keys:
                            gi = group_keys[key]
                            return ColRef(index=gi, name=group_labels[gi], type=group_types[gi])
                        if is_constant_expr(bound):
                            return bound
                        if isinstance(node, ast.Column):
                            raise BinderError(
                                f"column {node.label()} must appear in the GROUP BY clause or be used in an aggregate function"
                            )
                    return _map_ast_children(node, post_bind)
                if isinstance(node, ast.Func) and node.name in AGG_FUNCS:
                    return register_agg(node)
                if isinstance(node, ast.Column):
                    # an aggregate query where the column cannot be resolved at all
                    return self.bind_expr(node, scope, outer_scopes)
                return _map_ast_children(node, post_bind)
        else:
            g = 0
            group_bound = []
            group_labels = []
            group_types = []
            aggs = []
            agg_labels = []
            agg_types = []

            def post_bind(node: object) -> object:  # type: ignore[no-redef]
                return self.bind_expr(node, scope, outer_scopes)

        # ---- select list
        project_exprs: list[object] = []
        labels: list[str] = []
        for item in sel.items:
            if isinstance(item.expr, ast.Star):
                if is_agg:
                    raise BinderError("'*' is not supported in aggregate queries; list the grouped columns explicitly")
                if item.expr.table is None:
                    cols = scope.cols
                else:
                    cols = [c for c in scope.cols if c.alias == item.expr.table]
                    if not cols:
                        raise BinderError(f"no such table: {item.expr.table}")
                if not cols:
                    raise BinderError("SELECT * with no FROM clause")
                for c in cols:
                    project_exprs.append(ColRef(index=c.index, name=c.name, type=c.type, table=c.alias))
                    labels.append(c.name)
                continue
            be = post_bind(item.expr)
            project_exprs.append(be)
            labels.append(item.alias or self._label_for(be, item.expr))

        having = post_bind(sel.having) if sel.having is not None else None

        # ---- ORDER BY terms (after the select list so aggregate slots are registered)
        visible_n = len(project_exprs)
        sort_specs: list[tuple[int, bool]] = []  # (index into extended project, desc)
        hidden_exprs: list[object] = []
        hidden_labels: list[str] = []
        for order in sel.order_by:
            o = order.expr
            idx: int | None = None
            if isinstance(o, ast.Literal) and isinstance(o.value, int) and not isinstance(o.value, bool):
                if 1 <= o.value <= visible_n:
                    idx = o.value - 1
                else:
                    raise BinderError(f"ORDER BY position {o.value} is not in the select list")
            elif isinstance(o, ast.Column) and o.table is None:
                matches = [i for i, lab in enumerate(labels) if lab == o.name]
                if len(matches) == 1:
                    idx = matches[0]
                elif len(matches) > 1:
                    raise BinderError(f"ORDER BY {o.name!r} is ambiguous: it matches several output columns")
            if idx is not None:
                sort_specs.append((idx, order.desc))
                continue
            if sel.distinct:
                raise BinderError("for SELECT DISTINCT, ORDER BY expressions must appear in the select list")
            be = post_bind(o)
            key = _structural_key(be)
            found = None
            for i, pe in enumerate(project_exprs):
                if _structural_key(pe) == key:
                    found = i
                    break
            if found is not None:
                sort_specs.append((found, order.desc))
            else:
                hidden_exprs.append(be)
                hidden_labels.append(f"__order{len(hidden_exprs)}")
                sort_specs.append((visible_n + len(hidden_exprs) - 1, order.desc))

        # ---- assemble the plan bottom-up
        plan = source
        if where is not None:
            plan = Filter(labels=plan.labels, types=plan.types, child=plan, cond=where)
        if is_agg:
            all_labels = group_labels + agg_labels
            all_types: list[str | None] = group_types + agg_types
            plan = Aggregate(labels=all_labels, types=all_types, child=plan, group_exprs=group_bound, aggs=aggs)
            if having is not None:
                plan = Filter(labels=plan.labels, types=plan.types, child=plan, cond=having)
        extended = list(project_exprs) + list(hidden_exprs)
        extended_labels = list(labels) + list(hidden_labels)
        plan = Project(labels=extended_labels, types=[None] * len(extended), child=plan, exprs=extended)
        if sel.distinct:
            plan = Distinct(labels=list(labels), types=plan.types[:visible_n], child=plan)
        if sort_specs:
            keys = [(ColRef(idx, extended_labels[idx] if idx < len(extended_labels) else f"#{idx}"), desc) for idx, desc in sort_specs]
            plan = Sort(labels=plan.labels, types=plan.types, child=plan, keys=keys)
        if hidden_exprs:
            trim = [ColRef(i, labels[i]) for i in range(visible_n)]
            plan = Project(labels=list(labels), types=plan.types[:visible_n], child=plan, exprs=trim)
        limit = self._const_limit(sel.limit, "LIMIT")
        offset = self._const_limit(sel.offset, "OFFSET")
        if limit is not None or offset:
            plan = Limit(labels=plan.labels, types=plan.types, child=plan, limit=limit, offset=offset or 0)
        return plan

    # --------------------------------------------------------------- helpers
    def _select_has_aggregate(self, sel: ast.Select) -> bool:
        for item in sel.items:
            if _ast_has_agg(item.expr):
                return True
        if _ast_has_agg(sel.having):
            return True
        return any(_ast_has_agg(o.expr) for o in sel.order_by)

    def _label_for(self, bound: object, original: object) -> str:
        if isinstance(original, ast.Column):
            return original.name
        if isinstance(bound, ColRef):
            return bound.name
        return format_expr(bound)

    def _const_limit(self, node: object, what: str) -> int | None:
        if node is None:
            return None
        folded = fold_constants_expr(node)
        if not isinstance(folded, ast.Literal) or isinstance(folded.value, bool):
            raise BinderError(f"{what} must be a constant integer")
        value = folded.value
        if not isinstance(value, int):
            raise BinderError(f"{what} must be an integer")
        if value < 0:
            raise BinderError(f"{what} must not be negative")
        return value


# =================================================================== optimizer
def optimize(plan: Plan) -> Plan:
    """Logical optimization: constant folding, predicate pushdown, cross->inner."""
    children = [optimize(c) for c in plan_children(plan)]
    plan = with_children(plan, children)
    plan = _fold_plan_exprs(plan)
    if isinstance(plan, Filter):
        conjuncts = [fold_constants_expr(c) for c in split_and(fold_constants_expr(plan.cond))]
        keep = [c for c in conjuncts if not (isinstance(c, ast.Literal) and c.value is True)]
        if not keep:
            return plan.child
        return push_predicates(plan.child, keep)
    if isinstance(plan, Join):
        return plan
    return plan


def _fold_plan_exprs(plan: Plan) -> Plan:
    if isinstance(plan, Filter):
        return replace(plan, cond=fold_constants_expr(plan.cond))
    if isinstance(plan, Project):
        return replace(plan, exprs=[fold_constants_expr(e) for e in plan.exprs])
    if isinstance(plan, Join):
        return replace(plan, on=fold_constants_expr(plan.on) if plan.on is not None else None)
    if isinstance(plan, HashJoin):
        return replace(
            plan,
            left_keys=[fold_constants_expr(e) for e in plan.left_keys],
            right_keys=[fold_constants_expr(e) for e in plan.right_keys],
            residual=fold_constants_expr(plan.residual) if plan.residual is not None else None,
        )
    if isinstance(plan, Aggregate):
        return replace(
            plan,
            group_exprs=[fold_constants_expr(e) for e in plan.group_exprs],
            aggs=[replace(a, arg=fold_constants_expr(a.arg) if a.arg is not None else None) for a in plan.aggs],
        )
    if isinstance(plan, Sort):
        return replace(plan, keys=[(fold_constants_expr(e), d) for e, d in plan.keys])
    return plan


def push_predicates(node: Plan, preds: list[object]) -> Plan:
    """Push a list of predicates (in ``node``'s row layout) as far as semantics allow."""
    if not preds:
        return node
    if isinstance(node, Filter):
        return push_predicates(node.child, list(split_and(node.cond)) + preds)
    if isinstance(node, Join):
        left_n = len(node.left.labels)
        left_preds: list[object] = []
        right_preds: list[object] = []
        here: list[object] = []
        for p in preds:
            if has_subquery(p):
                here.append(p)
                continue
            refs = ref_indices(p)
            if not refs:
                here.append(p)
                continue
            if all(i < left_n for i in refs):
                left_preds.append(p)
            elif all(i >= left_n for i in refs) and node.kind != "LEFT":
                right_preds.append(remap_expr(p, {i: i - left_n for i in refs}))
            else:
                here.append(p)
        left = push_predicates(node.left, left_preds)
        right = push_predicates(node.right, right_preds)
        kind = node.kind
        new_on = node.on
        if kind in ("INNER", "CROSS") and here:
            if kind == "CROSS" and new_on is None:
                new_on = combine_and(here)
                here = []
                kind = "INNER"
            elif kind == "INNER":
                new_on = combine_and(([new_on] if new_on is not None else []) + here)
                here = []
        rebuilt = replace(node, kind=kind, left=left, right=right, on=new_on)
        if here:
            return Filter(labels=rebuilt.labels, types=rebuilt.types, child=rebuilt, cond=combine_and(here))
        return rebuilt
    if isinstance(node, Aggregate):
        g = len(node.group_exprs)
        pushable: list[object] = []
        stay: list[object] = []
        for p in preds:
            refs = ref_indices(p)
            if has_subquery(p) or not refs or any(i >= g for i in refs):
                stay.append(p)
            else:
                mapping = {i: node.group_exprs[i] for i in refs}
                pushable.append(remap_expr(p, mapping))
        child = push_predicates(node.child, pushable) if pushable else node.child
        rebuilt = replace(node, child=child)
        if stay:
            return Filter(labels=rebuilt.labels, types=rebuilt.types, child=rebuilt, cond=combine_and(stay))
        return rebuilt
    if isinstance(node, (Sort, Distinct)):
        return replace(node, child=push_predicates(node.child, preds))
    if isinstance(node, SetOp):
        return replace(node, left=push_predicates(node.left, preds), right=push_predicates(node.right, preds))
    # barriers: Project, SubqueryScan, Limit, base nodes
    return Filter(labels=node.labels, types=node.types, child=node, cond=combine_and(preds))


# ================================================================ cardinality
def estimate_rows(plan: Plan) -> int:
    if isinstance(plan, Scan):
        return max(plan.table.row_count, 0)
    if isinstance(plan, IndexScan):
        if plan.lo is not None and plan.hi is not None and plan.lo == plan.hi:
            return 1
        if plan.key_lo is not None and plan.key_hi is not None and plan.key_lo == plan.key_hi:
            return 1
        return max(1, plan.table.row_count // 10)
    if isinstance(plan, Values):
        return len(plan.rows)
    if isinstance(plan, Filter):
        return max(1, estimate_rows(plan.child) // 3)
    if isinstance(plan, Join):
        est = max(1, (estimate_rows(plan.left) * estimate_rows(plan.right)) // 3)
        return est if plan.kind != "LEFT" else max(estimate_rows(plan.left), est)
    if isinstance(plan, Aggregate):
        groups = len(plan.group_exprs)
        if groups == 0:
            return 1
        return max(1, estimate_rows(plan.child) // 10)
    if isinstance(plan, Limit):
        est = estimate_rows(plan.child)
        if plan.limit is not None:
            return min(est, plan.limit)
        return max(0, est - plan.offset)
    if isinstance(plan, SetOp):
        left, right = estimate_rows(plan.left), estimate_rows(plan.right)
        return left + (right if plan.all else max(0, right // 2))
    if isinstance(plan, (Project, Sort, Distinct, SubqueryScan)):
        return estimate_rows(plan.child)
    if isinstance(plan, HashJoin):
        est = max(1, (estimate_rows(plan.left) * estimate_rows(plan.right)) // 3)
        return est if plan.kind != "LEFT" else max(estimate_rows(plan.left), est)
    return 100


# ================================================================= physicalize
def to_physical(plan: Plan) -> Plan:
    if isinstance(plan, Filter):
        child = to_physical(plan.child)
        if isinstance(child, Scan):
            return _choose_index_scan(child, plan)
        return replace(plan, child=child)
    if isinstance(plan, Join):
        left = to_physical(plan.left)
        right = to_physical(plan.right)
        return _choose_join(plan, left, right)
    if isinstance(plan, (Project, SubqueryScan, Aggregate, Sort, Limit, Distinct)):
        return replace(plan, child=to_physical(plan.child))
    if isinstance(plan, SetOp):
        return replace(plan, left=to_physical(plan.left), right=to_physical(plan.right))
    return plan


def _equi_pair(cond: object, left_n: int) -> tuple[object, object] | None:
    if not isinstance(cond, ast.Binary) or cond.op != "=" or has_subquery(cond):
        return None
    lrefs = ref_indices(cond.left)
    rrefs = ref_indices(cond.right)
    if lrefs and rrefs and all(i < left_n for i in lrefs) and all(i >= left_n for i in rrefs):
        return cond.left, remap_expr(cond.right, {i: i - left_n for i in rrefs})
    if lrefs and rrefs and all(i >= left_n for i in lrefs) and all(i < left_n for i in rrefs):
        return cond.right, remap_expr(cond.left, {i: i - left_n for i in lrefs})
    return None


def _choose_join(plan: Join, left: Plan, right: Plan) -> Plan:
    if plan.kind == "CROSS" or plan.on is None:
        return replace(plan, left=left, right=right)
    left_n = len(left.labels)
    left_keys: list[object] = []
    right_keys: list[object] = []
    rest: list[object] = []
    for conjunction in split_and(plan.on):
        pair = _equi_pair(conjunction, left_n)
        if pair is None:
            rest.append(conjunction)
        else:
            left_keys.append(pair[0])
            right_keys.append(pair[1])
    if not left_keys:
        return replace(plan, left=left, right=right)
    residual = combine_and(rest)
    build_left = False if plan.kind == "LEFT" else estimate_rows(left) < estimate_rows(right)
    return HashJoin(
        labels=plan.labels,
        types=plan.types,
        kind=plan.kind,
        left=left,
        right=right,
        left_keys=left_keys,
        right_keys=right_keys,
        residual=residual,
        build_left=build_left,
    )


def _prefix_successor(prefix: bytes) -> bytes | None:
    """Smallest byte string greater than every string with ``prefix`` as a prefix."""
    data = bytearray(prefix)
    while data and data[-1] == 0xFF:
        data.pop()
    if not data:
        return None
    data[-1] += 1
    return bytes(data)


def _literal_for_column(expr: object, col_type: str) -> tuple[bool, object]:
    """Coerce a literal to a column type; NULL and incompatible values are unusable."""
    if not isinstance(expr, ast.Literal):
        return False, None
    value = expr.value
    if value is None:
        return False, None
    try:
        return True, coerce(value, col_type)
    except TypeMismatch:
        return False, None


_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}


def _collect_constraints(conjuncts: list[object], table: TableDef) -> dict[str, list[tuple[str, object, int]]]:
    """Find ``col <op> <literal>`` and ``col BETWEEN a AND b`` predicates per column."""
    constraints: dict[str, list[tuple[str, object, int]]] = {}
    for ci, cond in enumerate(conjuncts):
        if isinstance(cond, ast.Between) and isinstance(cond.expr, ColRef) and not cond.negated:
            if not (0 <= cond.expr.index < len(table.columns)):
                continue
            col = table.columns[cond.expr.index]
            ok_low, low = _literal_for_column(cond.low, col.type)
            ok_high, high = _literal_for_column(cond.high, col.type)
            if ok_low and ok_high:
                constraints.setdefault(col.name, []).append((">=", low, ci))
                constraints.setdefault(col.name, []).append(("<=", high, ci))
            continue
        if not isinstance(cond, ast.Binary) or cond.op not in _FLIP:
            continue
        left, right = cond.left, cond.right
        if isinstance(left, ColRef) and isinstance(right, ast.Literal):
            col_ref, lit, op = left, right, cond.op
        elif isinstance(right, ColRef) and isinstance(left, ast.Literal):
            col_ref, lit, op = right, left, _FLIP[cond.op]
        else:
            continue
        if not (0 <= col_ref.index < len(table.columns)):
            continue
        col = table.columns[col_ref.index]
        ok, value = _literal_for_column(lit, col.type)
        if not ok:
            continue
        constraints.setdefault(col.name, []).append((op, value, ci))
    return constraints


def _merge_int_bounds(items: list[tuple[str, object, int]]) -> tuple[int | None, int | None, bool, bool] | None:
    """Merge all constraints on one INT column; ``None`` means the range is empty."""
    lo: int | None = None
    hi: int | None = None
    lo_inc = hi_inc = True
    for op, value, _ci in items:
        value = int(value)  # type: ignore[arg-type]
        if op == "=":
            lo, hi, lo_inc, hi_inc = value, value, True, True
        elif op == ">":
            if lo is None or value > lo or (value == lo and lo_inc):
                lo, lo_inc = value, False
        elif op == ">=":
            if lo is None or value > lo or (value == lo and lo_inc):
                lo, lo_inc = value, True
        elif op == "<":
            if hi is None or value < hi or (value == hi and hi_inc):
                hi, hi_inc = value, False
        elif op == "<=":
            if hi is None or value < hi or (value == hi and hi_inc):
                hi, hi_inc = value, True
        if lo is not None and hi is not None and (lo > hi or (lo == hi and not (lo_inc and hi_inc))):
            return None
    return lo, hi, lo_inc, hi_inc


def _index_candidate(
    idx: IndexDef,
    constraints: dict[str, list[tuple[str, object, int]]],
    table: TableDef,
) -> dict | None:
    """Describe how ``idx`` can serve the collected predicates, or ``None``."""
    if idx.kind == "int":
        if len(idx.columns) != 1:
            return None
        items = constraints.get(idx.columns[0])
        if not items:
            return None
        bounds = _merge_int_bounds(items)
        if bounds is None:
            return {"index": idx, "empty": True}
        lo, hi, lo_inc, hi_inc = bounds
        eq_count = 1 if any(op == "=" for op, _value, _ci in items) else 0
        consumed = {ci for _op, _value, ci in items}
        return {
            "index": idx,
            "kind": "int",
            "lo": lo,
            "hi": hi,
            "lo_inc": lo_inc,
            "hi_inc": hi_inc,
            "consumed": consumed,
            "score": (eq_count, 1, 1, -len(idx.columns)),
        }
    types = [table.columns[table.column_index(name)].type for name in idx.columns]
    eq_values: list[object] = []
    consumed: set[int] = set()
    i = 0
    while i < len(idx.columns):
        items = constraints.get(idx.columns[i], [])
        eq_items = [(value, ci) for op, value, ci in items if op == "="]
        if not eq_items:
            break
        value = eq_items[0][0]
        eq_values.append(value)
        for op, item_value, ci in items:
            if op == "=" and item_value == value:
                consumed.add(ci)
        i += 1
    if i == 0:
        first_items = constraints.get(idx.columns[0], [])
        if not any(op != "=" for op, _value, _ci in first_items):
            return None
    base = encode_key(eq_values, types[:i]) if i else b""
    lo: bytes | None = None
    hi: bytes | None = None
    lo_inc = hi_inc = True
    lo_desc: str | None = None
    hi_desc: str | None = None
    has_range = False
    if i == len(idx.columns):
        lo = hi = base
        lo_inc = hi_inc = True
        lo_desc = hi_desc = repr(tuple(eq_values))
    else:
        bound_type = types[i]
        range_items = [
            (op, value, ci)
            for op, value, ci in constraints.get(idx.columns[i], [])
            if op != "="
        ]
        if range_items:
            has_range = True
            low_candidates: list[tuple[bytes, bool, object]] = []
            high_candidates: list[tuple[bytes, bool, object]] = []
            for op, value, _ci in range_items:
                encoded = encode_key_value(value, bound_type)
                if op == ">":
                    nxt = _prefix_successor(base + encoded)
                    if nxt is not None:
                        low_candidates.append((nxt, True, value))
                elif op == ">=":
                    low_candidates.append((base + encoded, True, value))
                elif op == "<":
                    high_candidates.append((base + encoded, False, value))
                elif op == "<=":
                    nxt = _prefix_successor(base + encoded)
                    if nxt is not None:
                        high_candidates.append((nxt, False, value))
            low_value: object = None
            high_value: object = None
            for cand, inc, value in low_candidates:
                if lo is None or cand > lo or (cand == lo and not inc and lo_inc):
                    lo, lo_inc, low_value = cand, inc, value
            for cand, inc, value in high_candidates:
                if hi is None or cand < hi or (cand == hi and not inc and hi_inc):
                    hi, hi_inc, high_value = cand, inc, value
            if lo is None and base:
                lo, lo_inc, low_value = base, True, None
            if hi is None and base:
                hi, hi_inc = _prefix_successor(base), False
                high_value = None
            if lo is not None and hi is not None and (lo > hi or (lo == hi and not (lo_inc and hi_inc))):
                return {"index": idx, "empty": True}
            if lo is not None:
                lo_desc = repr(tuple(eq_values + ([low_value] if low_value is not None else [])))
            else:
                lo_desc = "-inf"
            if hi is not None:
                if high_value is not None or not base:
                    hi_desc = repr(tuple(eq_values + ([high_value] if high_value is not None else [])))
                else:
                    hi_desc = "end of prefix"
            else:
                hi_desc = "inf"
        elif i > 0:
            lo, lo_inc = base, True
            hi, hi_inc = _prefix_successor(base), False
            lo_desc = repr(tuple(eq_values))
            hi_desc = "end of prefix"
        else:
            return None
    return {
        "index": idx,
        "kind": "bytes",
        "key_lo": lo,
        "key_hi": hi,
        "lo_inc": lo_inc,
        "hi_inc": hi_inc,
        "lo_desc": lo_desc,
        "hi_desc": hi_desc,
        "consumed": consumed,
        "score": (i, 1 if has_range else 0, 0, -len(idx.columns)),
    }


def _choose_index_scan(scan: Scan, filter_node: Filter) -> Plan:
    table = scan.table
    conjuncts = split_and(filter_node.cond)
    constraints = _collect_constraints(conjuncts, table)
    if not constraints:
        return Filter(labels=filter_node.labels, types=filter_node.types, child=scan, cond=filter_node.cond)
    best: dict | None = None
    for idx in table.indexes.values():
        cand = _index_candidate(idx, constraints, table)
        if cand is None:
            continue
        if cand.get("empty"):
            return Values(labels=list(scan.labels), types=list(scan.types), rows=[])
        if best is None or cand["score"] > best["score"]:
            best = cand
    if best is None:
        return Filter(labels=filter_node.labels, types=filter_node.types, child=scan, cond=filter_node.cond)
    idx = best["index"]
    if best["kind"] == "int":
        idx_scan = IndexScan(
            labels=list(scan.labels), types=list(scan.types), table=table, alias=scan.alias, index=idx,
            lo=best["lo"], hi=best["hi"], lo_inc=best["lo_inc"], hi_inc=best["hi_inc"],
        )
    else:
        idx_scan = IndexScan(
            labels=list(scan.labels), types=list(scan.types), table=table, alias=scan.alias, index=idx,
            lo_inc=best["lo_inc"], hi_inc=best["hi_inc"],
            key_lo=best["key_lo"], key_hi=best["key_hi"],
            lo_desc=best["lo_desc"], hi_desc=best["hi_desc"],
        )
    consumed: set[int] = best["consumed"]
    remaining = [c for ci, c in enumerate(conjuncts) if ci not in consumed]
    if remaining:
        return Filter(labels=idx_scan.labels, types=idx_scan.types, child=idx_scan, cond=combine_and(remaining))
    return idx_scan


# ==================================================================== EXPLAIN
def explain_plan(plan: Plan, stats: dict[int, tuple[int, float]] | None = None) -> str:
    lines: list[str] = []

    def visit(node: Plan, depth: int) -> None:
        lines.append("  " * depth + _node_line(node, stats))
        for ch in plan_children(node):
            visit(ch, depth + 1)

    visit(plan, 0)
    return "\n".join(lines)


def _node_line(node: Plan, stats: dict[int, tuple[int, float]] | None) -> str:
    if isinstance(node, IndexScan):
        if node.index.kind == "int":
            lo = "-inf" if node.lo is None else str(node.lo)
            hi = "inf" if node.hi is None else str(node.hi)
            head = f"IndexScan  table={node.table.name}  index={node.index.name}  lo={lo} ({'>=' if node.lo_inc else '>'})  hi={hi} ({'<=' if node.hi_inc else '<'})"
        else:
            lo = node.lo_desc if node.lo_desc is not None else "-inf"
            hi = node.hi_desc if node.hi_desc is not None else "inf"
            cols = ", ".join(node.index.columns)
            head = f"IndexScan  table={node.table.name}  index={node.index.name}  columns=({cols})  lo={lo}  hi={hi}"
    elif isinstance(node, Scan):
        head = f"SeqScan  table={node.table.name}  alias={node.alias}"
    elif isinstance(node, Values):
        head = f"Values  rows={len(node.rows)}"
    elif isinstance(node, Filter):
        head = f"Filter  cond={format_expr(node.cond)}"
    elif isinstance(node, Project):
        head = f"Project  exprs={', '.join(format_expr(e) for e in node.exprs)}"
    elif isinstance(node, HashJoin):
        lk = ", ".join(format_expr(e) for e in node.left_keys)
        rk = ", ".join(format_expr(e) for e in node.right_keys)
        res = f"  residual={format_expr(node.residual)}" if node.residual is not None else ""
        head = f"HashJoin  kind={node.kind}  keys=[{lk}] = [{rk}]  build={'left' if node.build_left else 'right'}{res}"
    elif isinstance(node, Join):
        on = f"  on={format_expr(node.on)}" if node.on is not None else ""
        head = f"NestedLoopJoin  kind={node.kind}{on}"
    elif isinstance(node, Aggregate):
        aggs = ", ".join(f"{a.func}({'DISTINCT ' if a.distinct else ''}{'*' if a.star else format_expr(a.arg)})" for a in node.aggs)
        head = f"HashAggregate  groups={len(node.group_exprs)}  aggs=[{aggs}]"
    elif isinstance(node, Sort):
        keys = ", ".join(f"{format_expr(e)} {'DESC' if d else 'ASC'}" for e, d in node.keys)
        head = f"Sort  keys=[{keys}]"
    elif isinstance(node, Limit):
        head = f"Limit  limit={node.limit}  offset={node.offset}"
    elif isinstance(node, Distinct):
        head = "Distinct"
    elif isinstance(node, SetOp):
        head = f"{node.op}{' ALL' if node.all else ''}"
    elif isinstance(node, SubqueryScan):
        head = f"SubqueryScan  alias={node.alias}"
    else:
        head = type(node).__name__
    est = estimate_rows(node)
    line = f"{head}  [est rows={est}]"
    if stats is not None and id(node) in stats:
        rows, dt = stats[id(node)]
        line += f"  [actual rows={rows}, time={dt * 1000:.2f}ms]"
    return line
