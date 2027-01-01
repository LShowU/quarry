"""Command line interface and REPL for quarry."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

from . import __version__
from .database import Database, Result
from .errors import QuarryError
from .importer import import_csv
from .parser import is_complete
from .values import format_value

HELP_TEXT = """\
Meta commands:
  .tables                 list tables
  .schema [table]         show CREATE-style schema
  .indexes                list indexes
  .import FILE TABLE      import a CSV file (header row required) into TABLE
  .read FILE              run SQL statements from FILE
  .mode table|csv|json    set the output format
  .timer on|off           show statement timing
  .help                   show this help
  .exit / .quit           leave the shell
"""


# ------------------------------------------------------------------ formatting
def format_table(columns: list[str], rows: list[tuple]) -> str:
    if not columns:
        return "(0 rows)"
    cells = [[format_value(v) for v in row] for row in rows]
    widths = [len(c) for c in columns]
    for row in cells:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = ["  ".join(c.ljust(widths[i]) for i, c in enumerate(columns)).rstrip()]
    lines.append("  ".join("-" * widths[i] for i in range(len(columns))))
    for row in cells:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
    lines.append(f"({len(rows)} row{'s' if len(rows) != 1 else ''})")
    return "\n".join(lines)


def format_csv(columns: list[str], rows: list[tuple]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if v is None else format_value(v) for v in row])
    return buf.getvalue().rstrip("\n")


def format_json(columns: list[str], rows: list[tuple]) -> str:
    payload = [dict(zip(columns, row)) for row in rows]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def format_result(result: Result, fmt: str = "table") -> str:
    if result.kind in ("select", "explain"):
        if fmt == "csv":
            return format_csv(result.columns, result.rows)
        if fmt == "json":
            return format_json(result.columns, result.rows)
        return format_table(result.columns, result.rows)
    return result.message


# ------------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quarry",
        description="A SQL database engine written from scratch: persistent B+ tree storage, WAL, transactions and a query optimizer.",
    )
    parser.add_argument("database", nargs="?", default=":memory:", help="database file (default: in-memory)")
    parser.add_argument("-c", "--command", action="append", metavar="SQL", help="run SQL and exit (repeatable)")
    parser.add_argument("-f", "--file", metavar="FILE", help="run SQL statements from FILE and exit")
    parser.add_argument("--format", choices=("table", "csv", "json"), default="table", help="output format (default: table)")
    parser.add_argument("--import", dest="import_file", metavar="CSV", help="import a CSV file (with header) and exit")
    parser.add_argument("--table", metavar="NAME", help="target table for --import (default: file stem)")
    parser.add_argument("--no-header", action="store_true", help="CSV has no header row (columns become col1, col2, ...)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-q", "--quiet", action="store_true", help="suppress DDL/DML status lines")
    return parser


def _print_result(result: Result, fmt: str, quiet: bool, out) -> None:
    if result.kind in ("ddl", "dml", "txn") and quiet:
        return
    print(format_result(result, fmt), file=out)


def _run_sql(db: Database, sql: str, fmt: str, quiet: bool, timer: bool, out) -> None:
    start = time.perf_counter()
    results = db.executescript(sql)
    elapsed = time.perf_counter() - start
    for result in results:
        _print_result(result, fmt, quiet, out)
    if timer:
        print(f"time: {elapsed * 1000:.2f} ms", file=out)


def repl(db: Database, fmt: str = "table", timer: bool = False, out=None) -> None:
    out = out or sys.stdout

    def meta(line: str) -> bool:
        """Handle a dot-command; return False to exit."""
        nonlocal fmt, timer
        parts = line.split()
        cmd = parts[0].lower()
        if cmd in (".exit", ".quit"):
            return False
        if cmd == ".help":
            print(HELP_TEXT, file=out)
        elif cmd == ".tables":
            print("  ".join(db.tables()) or "(no tables)", file=out)
        elif cmd == ".schema":
            schema = db.schema()
            names = [parts[1]] if len(parts) > 1 else list(schema)
            for name in names:
                if name not in schema:
                    print(f"no such table: {name}", file=out)
                    continue
                print(f"CREATE TABLE {name} (", file=out)
                print("  " + ",\n  ".join(schema[name]), file=out)
                print(");", file=out)
        elif cmd == ".indexes":
            for tname, table in db.catalog.tables.items():
                for idx in table.indexes.values():
                    kind = "UNIQUE " if idx.unique else ""
                    print(f"{idx.name}: {kind}INDEX ON {tname}({', '.join(idx.columns)})", file=out)
        elif cmd == ".mode":
            if len(parts) == 2 and parts[1] in ("table", "csv", "json"):
                fmt = parts[1]
            else:
                print("usage: .mode table|csv|json", file=out)
        elif cmd == ".timer":
            timer = len(parts) == 2 and parts[1] == "on"
        elif cmd == ".import":
            if len(parts) != 3:
                print("usage: .import FILE TABLE", file=out)
            else:
                rows, created = import_csv(db, parts[1], parts[2])
                print(f"imported {rows} row(s) into {parts[2]}" + (" (table created)" if created else ""), file=out)
        elif cmd == ".read":
            if len(parts) != 2:
                print("usage: .read FILE", file=out)
            else:
                _run_sql(db, Path(parts[1]).read_text(encoding="utf-8"), fmt, quiet=False, timer=timer, out=out)
        else:
            print(f"unknown command: {cmd} (try .help)", file=out)
        return True

    buffer = ""
    while True:
        prompt = "quarry> " if not buffer else "   ...> "
        try:
            line = input(prompt)
        except EOFError:
            print(file=out)
            break
        except KeyboardInterrupt:
            print(file=out)
            buffer = ""
            continue
        stripped = line.strip()
        if not buffer and stripped.startswith("."):
            try:
                if not meta(stripped):
                    break
            except QuarryError as exc:
                print(f"error: {exc}", file=out)
            continue
        if not buffer and not stripped:
            continue
        buffer = f"{buffer}\n{line}" if buffer else line
        if not is_complete(buffer):
            continue
        sql, buffer = buffer, ""
        try:
            _run_sql(db, sql, fmt, quiet=False, timer=timer, out=out)
        except QuarryError as exc:
            print(f"error: {exc}", file=out)
        except OSError as exc:
            print(f"error: {exc}", file=out)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        db = Database(args.database)
    except (OSError, QuarryError) as exc:
        print(f"quarry: cannot open {args.database}: {exc}", file=sys.stderr)
        return 2
    try:
        if args.import_file:
            table = args.table or Path(args.import_file).stem
            try:
                rows, created = import_csv(db, args.import_file, table, header=not args.no_header)
            except (OSError, QuarryError) as exc:
                print(f"quarry: import failed: {exc}", file=sys.stderr)
                return 1
            suffix = " (table created)" if created else ""
            print(f"imported {rows} row(s) into {table}{suffix}" + (f" in {args.database}" if args.database != ":memory:" else " in memory"))
            return 0
        if args.command or args.file:
            sql_chunks: list[str] = []
            if args.file:
                try:
                    sql_chunks.append(Path(args.file).read_text(encoding="utf-8"))
                except OSError as exc:
                    print(f"quarry: cannot read {args.file}: {exc}", file=sys.stderr)
                    return 2
            sql_chunks.extend(args.command or [])
            try:
                for sql in sql_chunks:
                    _run_sql(db, sql, args.format, args.quiet, False, sys.stdout)
            except (QuarryError, OSError) as exc:
                print(f"quarry: error: {exc}", file=sys.stderr)
                return 1
            return 0
        repl(db, fmt=args.format)
        return 0
    finally:
        db.close()
