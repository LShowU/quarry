"""AST node definitions for the SQL dialect quarry understands."""

from __future__ import annotations

from dataclasses import dataclass, field


# --------------------------------------------------------------------- expressions
@dataclass
class Literal:
    value: object


@dataclass
class Column:
    table: str | None
    name: str

    def label(self) -> str:
        return f"{self.table}.{self.name}" if self.table else self.name


@dataclass
class Star:
    table: str | None = None


@dataclass
class Unary:
    op: str  # "-" | "+" | "NOT"
    operand: object


@dataclass
class Binary:
    op: str
    left: object
    right: object


@dataclass
class IsNull:
    expr: object
    negated: bool = False


@dataclass
class Between:
    expr: object
    low: object
    high: object
    negated: bool = False


@dataclass
class InList:
    expr: object
    items: list[object]
    negated: bool = False


@dataclass
class InSubquery:
    expr: object
    select: "Select"
    negated: bool = False


@dataclass
class Like:
    expr: object
    pattern: object
    negated: bool = False


@dataclass
class Func:
    name: str  # lower-case function name
    args: list[object]
    distinct: bool = False
    star: bool = False


@dataclass
class Case:
    operand: object | None
    whens: list[tuple[object, object]]
    else_: object | None = None


@dataclass
class Subquery:
    select: "Select"


@dataclass
class Exists:
    select: "Select"
    negated: bool = False


# ------------------------------------------------------------------------ queries
@dataclass
class SelectItem:
    expr: object
    alias: str | None = None


@dataclass
class TableRef:
    name: str
    alias: str | None = None


@dataclass
class SubquerySource:
    select: "Select | Union"
    alias: str


@dataclass
class JoinSource:
    kind: str  # "INNER" | "LEFT" | "CROSS"
    left: object
    right: object
    on: object | None = None


@dataclass
class OrderItem:
    expr: object
    desc: bool = False


@dataclass
class Select:
    items: list[SelectItem]
    distinct: bool = False
    source: object | None = None
    where: object | None = None
    group_by: list[object] = field(default_factory=list)
    having: object | None = None
    order_by: list[OrderItem] = field(default_factory=list)
    limit: object | None = None
    offset: object | None = None


@dataclass
class Union:
    left: object
    right: object
    all: bool = False
    order_by: list = field(default_factory=list)
    limit: object | None = None
    offset: object | None = None


@dataclass
class Cte:
    """One named subquery of a ``WITH`` clause."""

    name: str
    select: object


@dataclass
class With:
    """``WITH name AS (query) [, ...] <query>``."""

    ctes: list[Cte]
    query: object


# --------------------------------------------------------------------- statements
@dataclass
class ColumnDef:
    name: str
    type: str
    not_null: bool = False
    primary_key: bool = False
    unique: bool = False
    default: object | None = None


@dataclass
class CreateTable:
    name: str
    columns: list[ColumnDef]
    if_not_exists: bool = False


@dataclass
class DropTable:
    name: str
    if_exists: bool = False


@dataclass
class CreateIndex:
    name: str
    table: str
    columns: list[str]
    unique: bool = False

    @property
    def column(self) -> str:
        """The leading indexed column (compatibility helper for single-column code)."""
        return self.columns[0]


@dataclass
class Insert:
    table: str
    columns: list[str] | None
    rows: list[list[object]] | None = None
    query: object | None = None  # ``INSERT INTO t SELECT ...``


@dataclass
class Update:
    table: str
    assignments: list[tuple[str, object]]
    where: object | None = None


@dataclass
class Delete:
    table: str
    where: object | None = None


@dataclass
class Begin:
    pass


@dataclass
class Commit:
    pass


@dataclass
class Rollback:
    pass


@dataclass
class Explain:
    stmt: object
    analyze: bool = False
