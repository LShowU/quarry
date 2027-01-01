"""Database: statement execution, DDL/DML, transactions and catalog upkeep."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from . import ast_nodes as ast
from .catalog import Catalog, ColumnInfo, IndexDef, TableDef
from .errors import (
    BinderError,
    ConstraintError,
    ExecutionError,
    TransactionError,
    TypeMismatch,
)
from .expr import eval_expr, fold_constants_expr, truthy
from .operators import ExecContext, execute
from .parser import parse_script, parse_sql
from .planner import Binder, Scope, ScopeCol, explain_plan, optimize, to_physical
from .storage.btree import BTree
from .storage.heap import HeapFile, pack_rid
from .storage.keytree import KeyTree
from .storage.pager import (
    CATALOG_PAGE,
    Pager,
    check_header,
    init_database_pages,
    read_catalog_page,
)
from .storage.txn import Transaction
from .storage.wal import recover_wal, wal_path_for
from .values import coerce, decode_row, encode_key, encode_row, normalise_type


@dataclass
class Result:
    kind: str  # "select" | "dml" | "ddl" | "txn" | "explain"
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    rowcount: int = -1
    message: str = ""


_EMPTY_SCOPE = Scope([])


class Database:
    """An embedded SQL database backed by a single file (or ``:memory:``)."""

    def __init__(self, path: str = ":memory:") -> None:
        self.path = str(path)
        self.memory = self.path == ":memory:"
        if self.memory:
            self.pager = Pager(None)
            self.wal = None
            init_database_pages(self.pager, Catalog.empty().to_json())
        else:
            self.pager = Pager(self.path)
            self.wal = wal_path_for(self.path)
            if self.pager.page_count == 0:
                init_database_pages(self.pager, Catalog.empty().to_json())
            else:
                check_header(self.pager)
                recover_wal(self.pager, self.wal)
        self.catalog = Catalog.from_json(read_catalog_page(self.pager))
        self._txn: Transaction | None = None
        self._store: Transaction | None = None

    # ------------------------------------------------------------- lifecycle
    @property
    def in_transaction(self) -> bool:
        return self._txn is not None

    @property
    def store(self) -> Transaction:
        if self._store is None:
            raise ExecutionError("no active statement")
        return self._store

    def close(self) -> None:
        if self._txn is not None:
            self._txn.rollback()
            self._txn = None
        self.pager.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ----------------------------------------------------------- entry points
    def execute(self, sql: str) -> Result:
        """Run a single SQL statement (autocommit unless inside BEGIN ... COMMIT)."""
        stmt = parse_sql(sql)
        return self._run_statement(stmt)

    def executescript(self, sql: str) -> list[Result]:
        return [self._run_statement(stmt) for stmt in parse_script(sql)]

    def begin(self) -> None:
        if self._txn is not None:
            raise TransactionError("a transaction is already active")
        self._txn = Transaction(self.pager, self.wal)

    def commit(self) -> None:
        if self._txn is None:
            raise TransactionError("no transaction is active")
        self._txn.commit()
        self._txn = None

    def rollback(self) -> None:
        if self._txn is None:
            raise TransactionError("no transaction is active")
        self._txn.rollback()
        self._txn = None
        self.catalog = Catalog.from_json(read_catalog_page(self.pager))

    def tables(self) -> list[str]:
        return sorted(self.catalog.tables)

    def schema(self) -> dict[str, list[str]]:
        """``{table: [column definitions]}`` for display in the REPL."""
        out: dict[str, list[str]] = {}
        for name, table in self.catalog.tables.items():
            defs = []
            for col in table.columns:
                parts = [col.name, col.type]
                if col.primary_key:
                    parts.append("PRIMARY KEY")
                if col.unique and not col.primary_key:
                    parts.append("UNIQUE")
                if col.not_null and not col.primary_key:
                    parts.append("NOT NULL")
                if col.default is not None:
                    parts.append(f"DEFAULT {col.default!r}")
                defs.append(" ".join(parts))
            out[name] = defs
        return out

    # -------------------------------------------------------------- execution
    def _run_statement(self, stmt: object) -> Result:
        if isinstance(stmt, ast.Begin):
            self.begin()
            return Result(kind="txn", message="BEGIN")
        if isinstance(stmt, ast.Commit):
            self.commit()
            return Result(kind="txn", message="COMMIT")
        if isinstance(stmt, ast.Rollback):
            self.rollback()
            return Result(kind="txn", message="ROLLBACK")
        explicit = self._txn is not None
        txn = self._txn if explicit else Transaction(self.pager, self.wal)
        self._store = txn
        snapshot = txn.savepoint()
        catalog_snapshot = self.catalog.to_json()
        try:
            result = self._dispatch(stmt, txn)
            if not explicit:
                txn.commit()
            return result
        except Exception:
            if explicit:
                txn.restore(snapshot)
            else:
                txn.rollback()
            self.catalog = Catalog.from_json(catalog_snapshot)
            raise
        finally:
            self._store = None

    def _dispatch(self, stmt: object, txn: Transaction) -> Result:
        if isinstance(stmt, (ast.Select, ast.Union, ast.With)):
            return self._select(stmt)
        if isinstance(stmt, ast.Explain):
            return self._explain(stmt)
        if isinstance(stmt, ast.CreateTable):
            return self._create_table(stmt, txn)
        if isinstance(stmt, ast.DropTable):
            return self._drop_table(stmt, txn)
        if isinstance(stmt, ast.CreateIndex):
            return self._create_index(stmt, txn)
        if isinstance(stmt, ast.Insert):
            return self._insert(stmt, txn)
        if isinstance(stmt, ast.Update):
            return self._update(stmt, txn)
        if isinstance(stmt, ast.Delete):
            return self._delete(stmt, txn)
        raise ExecutionError(f"unsupported statement: {type(stmt).__name__}")

    # ------------------------------------------------------------------ query
    def _plan_query(self, stmt: object):
        binder = Binder(self.catalog)
        logical = binder.bind_query(stmt, ())
        return to_physical(optimize(logical))

    def _select(self, stmt: object) -> Result:
        plan = self._plan_query(stmt)
        ctx = ExecContext(self)
        rows = list(execute(plan, ctx))
        return Result(kind="select", columns=list(plan.labels), rows=rows)

    def _explain(self, stmt: ast.Explain) -> Result:
        inner = stmt.stmt
        if not isinstance(inner, (ast.Select, ast.Union, ast.With)):
            raise BinderError("EXPLAIN is only supported for SELECT queries")
        plan = self._plan_query(inner)
        if stmt.analyze:
            stats: dict[int, tuple[int, float]] = {}
            ctx = ExecContext(self, stats=stats)
            list(execute(plan, ctx))
            text = explain_plan(plan, stats)
            return Result(kind="explain", columns=["plan"], rows=[(text,)], message="EXPLAIN ANALYZE")
        text = explain_plan(plan)
        return Result(kind="explain", columns=["plan"], rows=[(text,)], message="EXPLAIN")

    # -------------------------------------------------------------------- DDL
    def _sync_catalog(self, txn: Transaction) -> None:
        data = self.catalog.to_json()
        if len(data) > 4092:
            raise ExecutionError("catalog does not fit in one page; too many tables or indexes")
        page = bytearray(4096)
        page[0:4] = len(data).to_bytes(4, "little")
        page[4 : 4 + len(data)] = data
        txn.write_page(CATALOG_PAGE, page)

    def _create_table(self, stmt: ast.CreateTable, txn: Transaction) -> Result:
        if self.catalog.has_table(stmt.name):
            if stmt.if_not_exists:
                return Result(kind="ddl", message=f"CREATE TABLE {stmt.name} (already exists)")
            raise BinderError(f"table already exists: {stmt.name}")
        columns: list[ColumnInfo] = []
        seen: set[str] = set()
        pk_count = 0
        for cd in stmt.columns:
            if cd.name in seen:
                raise BinderError(f"duplicate column name: {cd.name}")
            seen.add(cd.name)
            try:
                typ = normalise_type(cd.type)
            except TypeMismatch:
                raise BinderError(f"unknown column type: {cd.type}") from None
            if cd.primary_key:
                pk_count += 1
                if pk_count > 1:
                    raise BinderError(f"table {stmt.name} has more than one primary key")
                if typ != "INT":
                    raise BinderError("PRIMARY KEY columns must be of type INT")
            if cd.unique and not cd.primary_key and typ != "INT":
                raise BinderError("UNIQUE constraints are only supported on INT columns")
            default = None
            if cd.default is not None:
                binder = Binder(self.catalog)
                folded = fold_constants_expr(binder.bind_expr(cd.default, _EMPTY_SCOPE, ()))
                if not isinstance(folded, ast.Literal):
                    raise BinderError(f"DEFAULT for column {cd.name} must be a constant")
                default = coerce(folded.value, typ, cd.name)
            columns.append(
                ColumnInfo(
                    name=cd.name,
                    type=typ,
                    not_null=bool(cd.not_null or cd.primary_key),
                    primary_key=bool(cd.primary_key),
                    unique=bool(cd.unique),
                    default=default,
                )
            )
        first, last = HeapFile.create(txn)
        table = TableDef(stmt.name, columns, first, last, 0, {})
        self.catalog.add_table(table)
        for col in columns:
            if col.primary_key:
                btree = BTree.create(txn)
                table.indexes[f"{table.name}_pk"] = IndexDef(f"{table.name}_pk", [col.name], True, btree.root_page)
            elif col.unique:
                iname = f"{table.name}_{col.name}_key"
                btree = BTree.create(txn)
                table.indexes[iname] = IndexDef(iname, [col.name], True, btree.root_page)
        self._sync_catalog(txn)
        return Result(kind="ddl", message=f"CREATE TABLE {stmt.name}")

    def _drop_table(self, stmt: ast.DropTable, txn: Transaction) -> Result:
        if not self.catalog.has_table(stmt.name):
            if stmt.if_exists:
                return Result(kind="ddl", message=f"DROP TABLE {stmt.name} (does not exist)")
            raise BinderError(f"no such table: {stmt.name}")
        self.catalog.drop_table(stmt.name)
        self._sync_catalog(txn)
        return Result(kind="ddl", message=f"DROP TABLE {stmt.name}")

    def _create_index(self, stmt: ast.CreateIndex, txn: Transaction) -> Result:
        table = self.catalog.table(stmt.table)
        columns = list(stmt.columns)
        if not columns:
            raise BinderError("an index needs at least one column")
        if len(set(columns)) != len(columns):
            raise BinderError(f"duplicate column in index {stmt.name}")
        for cname in columns:
            if table.column_index(cname) is None:
                raise BinderError(f"no such column: {stmt.table}.{cname}")
        if stmt.name in self.catalog.index_names():
            raise BinderError(f"index already exists: {stmt.name}")
        existing = table.index_for(columns[0])
        if existing is not None:
            raise BinderError(f"column {stmt.table}.{columns[0]} is already indexed by {existing.name}")
        types = [table.columns[table.column_index(cname)].type for cname in columns]
        heap = HeapFile(txn, table.first_page, table.last_page)
        if len(columns) == 1 and types[0] == "INT":
            btree = BTree.create(txn)
            for rid, data in heap.scan():
                values = decode_row(data, table.types)
                value = values[table.column_index(columns[0])]
                if value is None:
                    continue
                key = int(value)
                if stmt.unique and btree.has_key(key):
                    raise ConstraintError(_unique_message(table, columns))
                btree.insert(key, pack_rid(rid))
            table.indexes[stmt.name] = IndexDef(stmt.name, columns, bool(stmt.unique), btree.root_page)
        else:
            tree = KeyTree.create(txn)
            for rid, data in heap.scan():
                values = decode_row(data, table.types)
                key = _index_key(table, columns, values)
                if stmt.unique and _index_key_not_null(table, columns, values) and tree.has_key(key):
                    raise ConstraintError(_unique_message(table, columns))
                tree.insert(key, pack_rid(rid))
            table.indexes[stmt.name] = IndexDef(
                stmt.name, columns, bool(stmt.unique), tree.root_page, "bytes"
            )
        self._sync_catalog(txn)
        return Result(kind="ddl", message=f"CREATE INDEX {stmt.name}")

    # -------------------------------------------------------------------- DML
    def _insert(self, stmt: ast.Insert, txn: Transaction) -> Result:
        table = self.catalog.table(stmt.table)
        ncols = len(table.columns)
        if stmt.columns is None:
            col_indices = list(range(ncols))
        else:
            col_indices = []
            for cname in stmt.columns:
                ci = table.column_index(cname)
                if ci is None:
                    raise BinderError(f"table {table.name} has no column named {cname}")
                if ci in col_indices:
                    raise BinderError(f"duplicate column name: {cname}")
                col_indices.append(ci)
        if stmt.query is not None:
            # the query is materialised first, so it may read the table it inserts into
            rows: Iterator[tuple] | list[tuple] = self._query_rows(stmt.query)
        else:
            rows = self._const_rows(stmt.rows or [])
        heap = HeapFile(txn, table.first_page, table.last_page)
        rowcount = 0
        for raw_row in rows:
            if len(raw_row) != len(col_indices):
                raise BinderError(
                    f"INSERT has {len(raw_row)} value(s) for {len(col_indices)} target column(s)"
                )
            values: list[object] = [None] * ncols
            specified = set(col_indices)
            for ci, raw in zip(col_indices, raw_row):
                values[ci] = raw
            for i, col in enumerate(table.columns):
                if i in specified:
                    value = coerce(values[i], col.type, f"{table.name}.{col.name}")
                    if value is None and col.not_null:
                        raise ConstraintError(f"NOT NULL constraint failed: {table.name}.{col.name}")
                else:
                    value = col.default
                    if value is None and col.not_null:
                        raise ConstraintError(f"NOT NULL constraint failed: {table.name}.{col.name}")
                values[i] = value
            rid = heap.insert(encode_row(values, table.types))
            self._index_insert(table, txn, values, rid)
            rowcount += 1
        table.last_page = heap.last_page
        table.row_count += rowcount
        self._sync_catalog(txn)
        rows_word = "row" if rowcount == 1 else "rows"
        return Result(kind="dml", rowcount=rowcount, message=f"INSERT {rowcount} {rows_word}")

    def _const_rows(self, expr_rows: list[list[object]]) -> Iterator[tuple]:
        """Yield the value rows of ``INSERT ... VALUES``, evaluating the constants lazily."""
        binder = Binder(self.catalog)
        for expr_row in expr_rows:
            values: list[object] = []
            for expr in expr_row:
                bound = fold_constants_expr(binder.bind_expr(expr, _EMPTY_SCOPE, ()))
                if not isinstance(bound, ast.Literal):
                    raise BinderError("INSERT values must be constant expressions")
                values.append(bound.value)
            yield tuple(values)

    def _query_rows(self, query: object) -> list[tuple]:
        """Run the ``SELECT`` of ``INSERT ... SELECT`` and return its rows."""
        plan = self._plan_query(query)
        ctx = ExecContext(self)
        return list(execute(plan, ctx))

    def _index_insert(self, table: TableDef, txn: Transaction, values: list[object], rid: tuple[int, int]) -> None:
        for idx in table.indexes.values():
            if idx.kind == "int":
                ci = table.column_index(idx.columns[0])
                value = values[ci]
                if value is None:
                    continue
                key = int(value)
                btree = BTree(txn, idx.root)
                if idx.unique and btree.has_key(key):
                    raise ConstraintError(_unique_message(table, idx.columns))
                btree.insert(key, pack_rid(rid))
                idx.root = btree.root_page
            else:
                key = _index_key(table, idx.columns, values)
                tree = KeyTree(txn, idx.root)
                if idx.unique and _index_key_not_null(table, idx.columns, values) and tree.has_key(key):
                    raise ConstraintError(_unique_message(table, idx.columns))
                tree.insert(key, pack_rid(rid))
                idx.root = tree.root_page

    def _update(self, stmt: ast.Update, txn: Transaction) -> Result:
        table = self.catalog.table(stmt.table)
        binder = Binder(self.catalog)
        scope = _table_scope(table)
        assignments: list[tuple[int, object]] = []
        for cname, expr in stmt.assignments:
            ci = table.column_index(cname)
            if ci is None:
                raise BinderError(f"table {table.name} has no column named {cname}")
            if any(a[0] == ci for a in assignments):
                raise BinderError(f"column {cname} is assigned more than once")
            bound = fold_constants_expr(binder.bind_expr(expr, scope, ()))
            assignments.append((ci, bound))
        where = binder.bind_expr(stmt.where, scope, ()) if stmt.where is not None else None
        ctx = ExecContext(self)
        heap = HeapFile(txn, table.first_page, table.last_page)
        targets: list[tuple[tuple[int, int], tuple]] = []
        for rid, data in heap.scan():
            row = decode_row(data, table.types)
            if where is None or truthy(eval_expr(where, row, ctx)):
                targets.append((rid, row))
        rowcount = 0
        for rid, old_row in targets:
            new_values = list(old_row)
            for ci, bound in assignments:
                col = table.columns[ci]
                value = coerce(eval_expr(bound, old_row, ctx), col.type, f"{table.name}.{col.name}")
                if value is None and col.not_null:
                    raise ConstraintError(f"NOT NULL constraint failed: {table.name}.{col.name}")
                new_values[ci] = value
            new_rid = heap.update(rid, encode_row(new_values, table.types))
            if new_rid is None:
                continue
            for idx in table.indexes.values():
                if idx.kind == "int":
                    ci = table.column_index(idx.columns[0])
                    old_value = old_row[ci]
                    new_value = new_values[ci]
                    btree = BTree(txn, idx.root)
                    if old_value is not None:
                        btree.delete(int(old_value), pack_rid(rid))
                    if new_value is not None:
                        key = int(new_value)
                        if idx.unique and btree.has_key(key):
                            raise ConstraintError(_unique_message(table, idx.columns))
                        btree.insert(key, pack_rid(new_rid))
                    idx.root = btree.root_page
                else:
                    tree = KeyTree(txn, idx.root)
                    old_key = _index_key(table, idx.columns, old_row)
                    new_key = _index_key(table, idx.columns, new_values)
                    tree.delete(old_key, pack_rid(rid))
                    if idx.unique and _index_key_not_null(table, idx.columns, new_values) and tree.has_key(new_key):
                        raise ConstraintError(_unique_message(table, idx.columns))
                    tree.insert(new_key, pack_rid(new_rid))
                    idx.root = tree.root_page
            rowcount += 1
        table.last_page = heap.last_page
        self._sync_catalog(txn)
        rows_word = "row" if rowcount == 1 else "rows"
        return Result(kind="dml", rowcount=rowcount, message=f"UPDATE {rowcount} {rows_word}")

    def _delete(self, stmt: ast.Delete, txn: Transaction) -> Result:
        table = self.catalog.table(stmt.table)
        binder = Binder(self.catalog)
        scope = _table_scope(table)
        where = binder.bind_expr(stmt.where, scope, ()) if stmt.where is not None else None
        ctx = ExecContext(self)
        heap = HeapFile(txn, table.first_page, table.last_page)
        targets: list[tuple[tuple[int, int], tuple]] = []
        for rid, data in heap.scan():
            row = decode_row(data, table.types)
            if where is None or truthy(eval_expr(where, row, ctx)):
                targets.append((rid, row))
        rowcount = 0
        for rid, row in targets:
            if not heap.delete(rid):
                continue
            for idx in table.indexes.values():
                if idx.kind == "int":
                    ci = table.column_index(idx.columns[0])
                    value = row[ci]
                    if value is None:
                        continue
                    btree = BTree(txn, idx.root)
                    btree.delete(int(value), pack_rid(rid))
                    idx.root = btree.root_page
                else:
                    tree = KeyTree(txn, idx.root)
                    tree.delete(_index_key(table, idx.columns, row), pack_rid(rid))
                    idx.root = tree.root_page
            rowcount += 1
        table.row_count = max(0, table.row_count - rowcount)
        self._sync_catalog(txn)
        rows_word = "row" if rowcount == 1 else "rows"
        return Result(kind="dml", rowcount=rowcount, message=f"DELETE {rowcount} {rows_word}")


def _index_key(table: TableDef, columns: list[str], values: list[object] | tuple[object, ...]) -> bytes:
    """Encode the values of ``columns`` into one composite index key."""
    indices: list[int] = []
    types: list[str] = []
    for name in columns:
        ci = table.column_index(name)
        if ci is None:
            raise BinderError(f"table {table.name} has no column named {name}")
        indices.append(ci)
        types.append(table.columns[ci].type)
    return encode_key([values[ci] for ci in indices], types)


def _index_key_not_null(table: TableDef, columns: list[str], values: list[object] | tuple[object, ...]) -> bool:
    """True when every indexed column of the row is non-NULL (so UNIQUE applies)."""
    for name in columns:
        ci = table.column_index(name)
        if ci is None or values[ci] is None:
            return False
    return True


def _unique_message(table: TableDef, columns: list[str]) -> str:
    return "UNIQUE constraint failed: " + ", ".join(f"{table.name}.{name}" for name in columns)


def _table_scope(table: TableDef) -> Scope:
    return Scope([ScopeCol(table.name, c.name, i, c.type) for i, c in enumerate(table.columns)])
