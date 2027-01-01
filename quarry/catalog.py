"""Catalog: tables, columns and indexes, persisted as JSON in page 1."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .errors import BinderError, StorageError


@dataclass
class ColumnInfo:
    name: str
    type: str
    not_null: bool = False
    primary_key: bool = False
    unique: bool = False
    default: object = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.type,
            "not_null": self.not_null,
            "primary_key": self.primary_key,
            "unique": self.unique,
            "default": self.default,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ColumnInfo":
        return cls(
            name=d["name"],
            type=d["type"],
            not_null=bool(d.get("not_null", False)),
            primary_key=bool(d.get("primary_key", False)),
            unique=bool(d.get("unique", False)),
            default=d.get("default"),
        )


@dataclass
class IndexDef:
    name: str
    columns: list[str]
    unique: bool
    root: int
    #: ``"int"`` for the legacy int64 B+ tree, ``"bytes"`` for the byte-key tree
    kind: str = "int"

    @property
    def column(self) -> str:
        """The leading indexed column (compatibility helper for single-column code)."""
        return self.columns[0]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "columns": list(self.columns),
            "unique": self.unique,
            "root": self.root,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IndexDef":
        if "columns" in d:
            columns = [str(c) for c in d["columns"]]
        else:  # catalogs written before composite indexes stored a single ``column``
            columns = [str(d["column"])]
        return cls(
            name=d["name"],
            columns=columns,
            unique=bool(d["unique"]),
            root=int(d["root"]),
            kind=str(d.get("kind", "int")),
        )


@dataclass
class TableDef:
    name: str
    columns: list[ColumnInfo]
    first_page: int
    last_page: int
    row_count: int = 0
    indexes: dict[str, IndexDef] = field(default_factory=dict)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    @property
    def types(self) -> list[str]:
        return [c.type for c in self.columns]

    def column(self, name: str) -> ColumnInfo | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def column_index(self, name: str) -> int | None:
        for i, col in enumerate(self.columns):
            if col.name == name:
                return i
        return None

    def index_for(self, column: str) -> IndexDef | None:
        """Return the first index whose leading column is ``column``."""
        for idx in self.indexes.values():
            if idx.columns and idx.columns[0] == column:
                return idx
        return None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "columns": [c.to_dict() for c in self.columns],
            "first_page": self.first_page,
            "last_page": self.last_page,
            "row_count": self.row_count,
            "indexes": {k: v.to_dict() for k, v in self.indexes.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TableDef":
        return cls(
            name=d["name"],
            columns=[ColumnInfo.from_dict(c) for c in d["columns"]],
            first_page=int(d["first_page"]),
            last_page=int(d["last_page"]),
            row_count=int(d.get("row_count", 0)),
            indexes={k: IndexDef.from_dict(v) for k, v in d.get("indexes", {}).items()},
        )


class Catalog:
    """In-memory schema; serialised to/from the catalog page on every commit."""

    def __init__(self) -> None:
        self.tables: dict[str, TableDef] = {}

    # ------------------------------------------------------------------ lookup
    def table(self, name: str) -> TableDef:
        try:
            return self.tables[name]
        except KeyError:
            raise BinderError(f"no such table: {name}") from None

    def has_table(self, name: str) -> bool:
        return name in self.tables

    def add_table(self, table: TableDef) -> None:
        if table.name in self.tables:
            raise BinderError(f"table already exists: {table.name}")
        self.tables[table.name] = table

    def drop_table(self, name: str) -> TableDef:
        if name not in self.tables:
            raise BinderError(f"no such table: {name}")
        return self.tables.pop(name)

    def index_names(self) -> list[str]:
        return [idx.name for t in self.tables.values() for idx in t.indexes.values()]

    def add_index(self, table_name: str, index: IndexDef) -> None:
        if index.name in self.index_names():
            raise BinderError(f"index already exists: {index.name}")
        self.table(table_name).indexes[index.name] = index

    # ------------------------------------------------------------ persistence
    def to_json(self) -> bytes:
        payload = {"format": 1, "tables": {name: t.to_dict() for name, t in self.tables.items()}}
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    @classmethod
    def from_json(cls, data: bytes | str) -> "Catalog":
        if not data:
            return cls()
        try:
            payload = json.loads(data)
        except ValueError as exc:
            raise StorageError(f"corrupt catalog: {exc}") from None
        cat = cls()
        for name, t in payload.get("tables", {}).items():
            cat.tables[name] = TableDef.from_dict(t)
        return cat

    @classmethod
    def empty(cls) -> "Catalog":
        return cls()
