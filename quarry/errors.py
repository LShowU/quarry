"""Exception hierarchy for quarry."""

from __future__ import annotations


class QuarryError(Exception):
    """Base class for all quarry errors."""


class ParseError(QuarryError):
    """The SQL text could not be tokenised or parsed."""

    def __init__(self, message: str, pos: int | None = None, sql: str | None = None) -> None:
        self.pos = pos
        self.sql = sql
        text = message
        if pos is not None and sql is not None:
            line = sql.count("\n", 0, pos) + 1
            line_start = sql.rfind("\n", 0, pos) + 1
            col = pos - line_start + 1
            snippet = sql.splitlines()[line - 1] if sql.splitlines() else sql
            text = f"{message} (line {line}, column {col}: {snippet!r})"
        super().__init__(text)


class BinderError(QuarryError):
    """The statement is syntactically fine but semantically invalid."""


class ExecutionError(QuarryError):
    """Something went wrong while executing a statement."""


class ConstraintError(ExecutionError):
    """NOT NULL / UNIQUE / PRIMARY KEY violation."""


class TypeMismatch(ExecutionError):
    """A value does not fit the column type it is stored in."""


class StorageError(QuarryError):
    """Corruption or I/O failure in the storage layer."""


class TransactionError(QuarryError):
    """Transaction state error (e.g. COMMIT without BEGIN)."""
