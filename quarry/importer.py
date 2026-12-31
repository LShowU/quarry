"""CSV import helper: infer types, create the table if needed, load rows."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from .database import Database
from .errors import QuarryError
from .values import INT, REAL, TEXT

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_TRUE = {"true", "t", "yes"}
_FALSE = {"false", "f", "no"}


def _clean_name(name: str, index: int) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", name.strip().lower()).strip("_")
    if not cleaned:
        cleaned = f"col{index + 1}"
    if cleaned[0].isdigit():
        cleaned = "c_" + cleaned
    return cleaned


def _infer_type(values: list[str]) -> str:
    non_empty = [v for v in values if v != ""]
    if not non_empty:
        return TEXT
    if all(_INT_RE.match(v) for v in non_empty) and all(-(2**63) <= int(v) < 2**63 for v in non_empty):
        return INT
    if all(_FLOAT_RE.match(v) for v in non_empty):
        return REAL
    return TEXT


def _literal(typ: str, raw: str) -> str:
    if raw == "":
        return "NULL"
    if typ == INT:
        return str(int(raw))
    if typ == REAL:
        return repr(float(raw))
    return "'" + raw.replace("'", "''") + "'"


def import_csv(
    db: Database,
    path: str | Path,
    table: str,
    *,
    header: bool = True,
    delimiter: str = ",",
    create: bool = True,
) -> tuple[int, bool]:
    """Import a CSV file into ``table``; returns ``(rows_imported, table_created)``."""
    path = Path(path)
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle, delimiter=delimiter) if any(cell.strip() for cell in row)]
    if not rows:
        return 0, False
    if header:
        names = [_clean_name(cell, i) for i, cell in enumerate(rows[0])]
        data = rows[1:]
    else:
        names = [f"col{i + 1}" for i in range(len(rows[0]))]
        data = rows
    if not names:
        return 0, False
    created = False
    if not db.catalog.has_table(table):
        if not create:
            raise QuarryError(f"no such table: {table}")
        columns = []
        for i, name in enumerate(names):
            col_values = [r[i] for r in data if i < len(r)]
            columns.append(f"{name} {_infer_type(col_values)}")
        db.execute(f'CREATE TABLE "{table}" ({", ".join(columns)})')
        created = True
    existing = db.catalog.table(table)
    target = []
    for i, name in enumerate(names):
        ci = existing.column_index(name)
        if ci is None:
            raise QuarryError(f"table {table} has no column named {name}")
        target.append((ci, existing.columns[ci].type))
    col_list = ", ".join(f'"{names[i]}"' for i in range(len(names)))
    imported = 0
    batch: list[str] = []
    own_txn = not db.in_transaction
    if own_txn:
        db.begin()
    try:
        for row in data:
            if len(row) != len(names):
                raise QuarryError(f"CSV row has {len(row)} fields, expected {len(names)}: {row!r}")
            values = ", ".join(_literal(typ, raw) for (_ci, typ), raw in zip(target, row))
            batch.append(f"({values})")
            if len(batch) >= 200:
                db.execute(f'INSERT INTO "{table}" ({col_list}) VALUES {", ".join(batch)}')
                imported += len(batch)
                batch = []
        if batch:
            db.execute(f'INSERT INTO "{table}" ({col_list}) VALUES {", ".join(batch)}')
            imported += len(batch)
        if own_txn:
            db.commit()
    except Exception:
        if own_txn and db.in_transaction:
            db.rollback()
        raise
    return imported, created
