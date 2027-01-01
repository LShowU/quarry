"""Hand-written SQL lexer.

Identifiers are folded to lower case unless double-quoted; keywords are
returned as ``keyword`` tokens with their upper-case spelling.  A few words
that are commonly used as column names (``key``, ``text``, ``count`` ...) stay
plain identifiers and are recognised contextually by the parser.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ParseError

KEYWORDS = {
    "SELECT", "FROM", "WHERE", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC",
    "LIMIT", "OFFSET", "AS", "AND", "OR", "NOT", "NULL", "IS", "IN", "BETWEEN",
    "LIKE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS", "ON",
    "USING", "CREATE", "TABLE", "DROP", "INSERT", "INTO", "VALUES", "UPDATE",
    "SET", "DELETE", "PRIMARY", "UNIQUE", "DEFAULT", "BEGIN", "COMMIT",
    "ROLLBACK", "EXPLAIN", "ANALYZE", "DISTINCT", "UNION", "ALL", "EXISTS",
    "CASE", "WHEN", "THEN", "ELSE", "END", "TRUE", "FALSE", "IF", "INDEX",
    "WITH",
}

_TWO_CHAR_OPS = {"<=", ">=", "<>", "!="}
_ONE_CHAR_OPS = set("=<>+-*/%(),;.")
_DIGITS = set("0123456789")
_IDENT_START = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_IDENT_CONT = _IDENT_START | _DIGITS


@dataclass(frozen=True)
class Token:
    kind: str  # keyword | ident | int | float | string | op | eof
    value: str
    pos: int

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"Token({self.kind}, {self.value!r}, {self.pos})"


def tokenize(sql: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                raise ParseError("unterminated /* comment", i, sql)
            i = end + 2
            continue
        if ch in _DIGITS or (ch == "." and i + 1 < n and sql[i + 1] in _DIGITS):
            start = i
            is_float = False
            while i < n and sql[i] in _DIGITS:
                i += 1
            if i < n and sql[i] == ".":
                is_float = True
                i += 1
                while i < n and sql[i] in _DIGITS:
                    i += 1
            if i < n and sql[i] in "eE":
                j = i + 1
                if j < n and sql[j] in "+-":
                    j += 1
                if j < n and sql[j] in _DIGITS:
                    is_float = True
                    i = j
                    while i < n and sql[i] in _DIGITS:
                        i += 1
            text = sql[start:i]
            tokens.append(Token("float" if is_float else "int", text, start))
            continue
        if ch == "'":
            start = i
            i += 1
            parts: list[str] = []
            while True:
                if i >= n:
                    raise ParseError("unterminated string literal", start, sql)
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        parts.append("'")
                        i += 2
                        continue
                    i += 1
                    break
                parts.append(sql[i])
                i += 1
            tokens.append(Token("string", "".join(parts), start))
            continue
        if ch == '"':
            start = i
            i += 1
            parts = []
            while True:
                if i >= n:
                    raise ParseError("unterminated quoted identifier", start, sql)
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        parts.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                parts.append(sql[i])
                i += 1
            tokens.append(Token("ident", "".join(parts), start))
            continue
        if ch in _IDENT_START:
            start = i
            while i < n and sql[i] in _IDENT_CONT:
                i += 1
            word = sql[start:i]
            upper = word.upper()
            if upper in KEYWORDS:
                tokens.append(Token("keyword", upper, start))
            else:
                tokens.append(Token("ident", word.lower(), start))
            continue
        two = sql[i : i + 2]
        if two in _TWO_CHAR_OPS:
            tokens.append(Token("op", two, i))
            i += 2
            continue
        if ch in _ONE_CHAR_OPS:
            tokens.append(Token("op", ch, i))
            i += 1
            continue
        raise ParseError(f"unexpected character {ch!r}", i, sql)
    tokens.append(Token("eof", "", n))
    return tokens
