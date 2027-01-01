"""Recursive-descent parser for the quarry SQL dialect."""

from __future__ import annotations

from . import ast_nodes as ast
from .errors import ParseError
from .lexer import Token, tokenize

_COMPARISONS = {"=", "!=", "<>", "<", "<=", ">", ">="}
_STATEMENT_STARTS = {"SELECT", "CREATE", "DROP", "INSERT", "UPDATE", "DELETE", "BEGIN", "COMMIT", "ROLLBACK", "EXPLAIN", "WITH"}
_TYPE_WORDS = {"INT", "INTEGER", "BIGINT", "SMALLINT", "REAL", "FLOAT", "DOUBLE", "NUMERIC", "TEXT", "VARCHAR", "CHAR", "STRING", "BOOL", "BOOLEAN"}


class Parser:
    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.tokens = tokenize(sql)
        self.pos = 0

    # ------------------------------------------------------------------ helpers
    def peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def at_kw(self, *words: str) -> bool:
        tok = self.peek()
        return tok.kind == "keyword" and tok.value in words

    def accept_kw(self, word: str) -> bool:
        if self.at_kw(word):
            self.advance()
            return True
        return False

    def expect_kw(self, word: str) -> Token:
        if not self.at_kw(word):
            self.fail(f"expected {word}")
        return self.advance()

    def at_op(self, *ops: str) -> bool:
        tok = self.peek()
        return tok.kind == "op" and tok.value in ops

    def accept_op(self, op: str) -> bool:
        if self.at_op(op):
            self.advance()
            return True
        return False

    def expect_op(self, op: str) -> Token:
        if not self.at_op(op):
            self.fail(f"expected {op!r}")
        return self.advance()

    def fail(self, message: str, tok: Token | None = None) -> None:
        tok = tok or self.peek()
        got = "end of input" if tok.kind == "eof" else repr(tok.value)
        raise ParseError(f"{message}, got {got}", tok.pos, self.sql)

    def expect_ident(self, what: str = "identifier") -> str:
        tok = self.peek()
        if tok.kind != "ident":
            self.fail(f"expected {what}")
        self.advance()
        return tok.value

    def soft_word(self, word: str) -> bool:
        """True when the current token is ``word`` as either keyword or identifier."""
        tok = self.peek()
        return tok.kind in ("ident", "keyword") and tok.value.upper() == word

    # --------------------------------------------------------------- statements
    def parse_statement(self) -> object:
        tok = self.peek()
        if tok.kind == "eof":
            self.fail("empty statement")
        if self.accept_kw("EXPLAIN"):
            analyze = self.accept_kw("ANALYZE")
            inner = self.parse_statement()
            return ast.Explain(inner, analyze)
        if self.at_kw("SELECT"):
            return self.parse_query()
        if self.accept_kw("WITH"):
            return self.parse_with()
        if self.accept_kw("CREATE"):
            return self.parse_create()
        if self.accept_kw("DROP"):
            return self.parse_drop()
        if self.accept_kw("INSERT"):
            return self.parse_insert()
        if self.accept_kw("UPDATE"):
            return self.parse_update()
        if self.accept_kw("DELETE"):
            return self.parse_delete()
        if self.accept_kw("BEGIN"):
            return ast.Begin()
        if self.accept_kw("COMMIT"):
            return ast.Commit()
        if self.accept_kw("ROLLBACK"):
            return ast.Rollback()
        self.fail("expected a SQL statement")

    def parse_script(self) -> list[object]:
        """Parse a script of statements separated by ``;``."""
        statements: list[object] = []
        while True:
            while self.accept_op(";"):
                pass
            if self.peek().kind == "eof":
                return statements
            statements.append(self.parse_statement())
            if self.peek().kind == "eof":
                return statements
            self.expect_op(";")

    # ------------------------------------------------------------------ CREATE
    def parse_create(self) -> object:
        if self.accept_kw("TABLE"):
            if_not_exists = False
            if self.accept_kw("IF"):
                self.expect_kw("NOT")
                self.expect_kw("EXISTS")
                if_not_exists = True
            name = self.expect_ident("table name")
            self.expect_op("(")
            columns = [self.parse_column_def()]
            while self.accept_op(","):
                columns.append(self.parse_column_def())
            self.expect_op(")")
            return ast.CreateTable(name, columns, if_not_exists)
        if self.at_kw("UNIQUE") or self.at_kw("INDEX"):
            unique = self.accept_kw("UNIQUE")
            self.expect_kw("INDEX")
            name = self.expect_ident("index name")
            self.expect_kw("ON")
            table = self.expect_ident("table name")
            self.expect_op("(")
            columns = [self.expect_ident("column name")]
            while self.accept_op(","):
                columns.append(self.expect_ident("column name"))
            self.expect_op(")")
            return ast.CreateIndex(name, table, columns, unique)
        self.fail("expected TABLE or INDEX after CREATE")

    def parse_column_def(self) -> ast.ColumnDef:
        if self.peek().kind == "keyword" and self.peek().value in ("PRIMARY", "UNIQUE"):
            self.fail("table-level PRIMARY KEY / UNIQUE constraints are not supported; declare them on the column")
        name = self.expect_ident("column name")
        type_tok = self.peek()
        if type_tok.kind not in ("ident", "keyword"):
            self.fail("expected a column type")
        self.advance()
        typ = type_tok.value.upper()
        col = ast.ColumnDef(name, typ)
        while True:
            if self.accept_kw("NOT"):
                self.expect_kw("NULL")
                col.not_null = True
            elif self.accept_kw("NULL"):
                pass
            elif self.accept_kw("PRIMARY"):
                if not self.soft_word("KEY"):
                    self.fail("expected KEY after PRIMARY")
                self.advance()
                col.primary_key = True
                col.not_null = True
            elif self.accept_kw("UNIQUE"):
                col.unique = True
            elif self.accept_kw("DEFAULT"):
                col.default = self.parse_unary()
            else:
                return col

    def parse_drop(self) -> object:
        self.expect_kw("TABLE")
        if_exists = False
        if self.accept_kw("IF"):
            self.expect_kw("EXISTS")
            if_exists = True
        return ast.DropTable(self.expect_ident("table name"), if_exists)

    # ------------------------------------------------------------------ INSERT
    def parse_insert(self) -> ast.Insert:
        self.expect_kw("INTO")
        table = self.expect_ident("table name")
        columns: list[str] | None = None
        if self.accept_op("("):
            columns = [self.expect_ident("column name")]
            while self.accept_op(","):
                columns.append(self.expect_ident("column name"))
            self.expect_op(")")
        if self.at_kw("SELECT"):
            return ast.Insert(table, columns, None, self.parse_query())
        self.expect_kw("VALUES")
        rows: list[list[object]] = []
        while True:
            self.expect_op("(")
            row = [self.parse_expr()]
            while self.accept_op(","):
                row.append(self.parse_expr())
            self.expect_op(")")
            rows.append(row)
            if not self.accept_op(","):
                break
        return ast.Insert(table, columns, rows)

    # ------------------------------------------------------------------ UPDATE
    def parse_update(self) -> ast.Update:
        table = self.expect_ident("table name")
        self.expect_kw("SET")
        assignments: list[tuple[str, object]] = []
        while True:
            col = self.expect_ident("column name")
            self.expect_op("=")
            assignments.append((col, self.parse_expr()))
            if not self.accept_op(","):
                break
        where = self.parse_expr() if self.accept_kw("WHERE") else None
        return ast.Update(table, assignments, where)

    # ------------------------------------------------------------------ DELETE
    def parse_delete(self) -> ast.Delete:
        self.expect_kw("FROM")
        table = self.expect_ident("table name")
        where = self.parse_expr() if self.accept_kw("WHERE") else None
        return ast.Delete(table, where)

    # ------------------------------------------------------------------ SELECT
    def parse_query(self) -> object:
        first = self.parse_select_core()
        if not self.at_kw("UNION"):
            self.parse_select_tail(first)
            return first
        node: object = first
        while self.accept_kw("UNION"):
            all_ = self.accept_kw("ALL")
            right = self.parse_select_core()
            node = ast.Union(node, right, all_)
        order_by, limit, offset = self.parse_tail_parts()
        assert isinstance(node, ast.Union)
        node.order_by = order_by
        node.limit = limit
        node.offset = offset
        return node

    def parse_select_core(self) -> ast.Select:
        self.expect_kw("SELECT")
        distinct = False
        if self.accept_kw("DISTINCT"):
            distinct = True
        else:
            self.accept_kw("ALL")
        items = [self.parse_select_item()]
        while self.accept_op(","):
            items.append(self.parse_select_item())
        sel = ast.Select(items=items, distinct=distinct)
        if self.accept_kw("FROM"):
            sel.source = self.parse_from()
        if self.accept_kw("WHERE"):
            sel.where = self.parse_expr()
        if self.accept_kw("GROUP"):
            self.expect_kw("BY")
            sel.group_by = [self.parse_expr()]
            while self.accept_op(","):
                sel.group_by.append(self.parse_expr())
        if self.accept_kw("HAVING"):
            sel.having = self.parse_expr()
        return sel

    def parse_tail_parts(self) -> tuple[list, object | None, object | None]:
        order_by: list = []
        limit = None
        offset = None
        if self.accept_kw("ORDER"):
            self.expect_kw("BY")
            order_by = [self.parse_order_item()]
            while self.accept_op(","):
                order_by.append(self.parse_order_item())
        while True:
            if self.accept_kw("LIMIT"):
                limit = self.parse_unary()
                if self.accept_kw("OFFSET"):
                    offset = self.parse_unary()
            elif self.accept_kw("OFFSET"):
                offset = self.parse_unary()
            else:
                break
        return order_by, limit, offset

    def parse_select_tail(self, sel: ast.Select) -> None:
        sel.order_by, sel.limit, sel.offset = self.parse_tail_parts()

    def parse_select_item(self) -> ast.SelectItem:
        if self.at_op("*"):
            self.advance()
            return ast.SelectItem(ast.Star(None), None)
        if self.peek().kind == "ident" and self.peek(1).kind == "op" and self.peek(1).value == "." and self.peek(2).kind == "op" and self.peek(2).value == "*":
            table = self.advance().value
            self.advance()
            self.advance()
            return ast.SelectItem(ast.Star(table), None)
        expr = self.parse_expr()
        alias = None
        if self.accept_kw("AS"):
            alias = self.expect_ident("column alias")
        elif self.peek().kind == "ident":
            alias = self.advance().value
        return ast.SelectItem(expr, alias)

    def parse_order_item(self) -> ast.OrderItem:
        expr = self.parse_expr()
        desc = False
        if self.accept_kw("DESC"):
            desc = True
        else:
            self.accept_kw("ASC")
        return ast.OrderItem(expr, desc)

    def parse_from(self) -> object:
        source = self.parse_table_factor()
        while True:
            if self.accept_op(","):
                right = self.parse_table_factor()
                source = ast.JoinSource("CROSS", source, right, None)
            elif self.at_kw("JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "OUTER"):
                source = self.parse_join(source)
            else:
                return source

    def parse_join(self, left: object) -> ast.JoinSource:
        kind = "INNER"
        if self.accept_kw("INNER"):
            kind = "INNER"
        elif self.accept_kw("LEFT"):
            kind = "LEFT"
            self.accept_kw("OUTER")
        elif self.accept_kw("CROSS"):
            kind = "CROSS"
        elif self.at_kw("RIGHT", "FULL"):
            self.fail("RIGHT/FULL OUTER JOIN is not supported")
        else:
            self.accept_kw("OUTER")
        self.expect_kw("JOIN")
        right = self.parse_table_factor()
        on = None
        if self.accept_kw("ON"):
            on = self.parse_expr()
        elif self.at_kw("USING"):
            self.fail("USING is not supported; use ON")
        return ast.JoinSource(kind, left, right, on)

    def parse_table_factor(self) -> object:
        if self.at_op("("):
            self.advance()
            if self.at_kw("SELECT"):
                select = self.parse_query()
                self.expect_op(")")
                self.accept_kw("AS")
                alias = self.expect_ident("subquery alias")
                return ast.SubquerySource(select, alias)
            self.fail("expected SELECT after '(' in FROM")
        name = self.expect_ident("table name")
        alias = None
        if self.accept_kw("AS"):
            alias = self.expect_ident("table alias")
        elif self.peek().kind == "ident":
            alias = self.advance().value
        return ast.TableRef(name, alias)

    # ------------------------------------------------------------------ WITH
    def parse_with(self) -> ast.With:
        """Parse ``WITH name AS (query) [, name AS (query)]* <query>``."""
        if self.soft_word("RECURSIVE") and not self._next_is_as():
            self.fail("WITH RECURSIVE is not supported", self.peek())
        ctes: list[ast.Cte] = []
        while True:
            name = self.expect_ident("query name")
            if self.at_op("("):
                self.fail("a column list on a WITH query is not supported; alias the columns in its SELECT instead")
            self.expect_kw("AS")
            self.expect_op("(")
            select = self.parse_query()
            self.expect_op(")")
            ctes.append(ast.Cte(name, select))
            if not self.accept_op(","):
                break
        return ast.With(ctes, self.parse_query())

    def _next_is_as(self) -> bool:
        """True when the token after the current one is ``AS``."""
        tok = self.peek(1)
        return tok.kind == "keyword" and tok.value == "AS"

    # -------------------------------------------------------------- expressions
    def parse_expr(self) -> object:
        return self.parse_or()

    def parse_or(self) -> object:
        left = self.parse_and()
        while self.accept_kw("OR"):
            left = ast.Binary("OR", left, self.parse_and())
        return left

    def parse_and(self) -> object:
        left = self.parse_not()
        while self.accept_kw("AND"):
            left = ast.Binary("AND", left, self.parse_not())
        return left

    def parse_not(self) -> object:
        if self.accept_kw("NOT"):
            return ast.Unary("NOT", self.parse_not())
        return self.parse_comparison()

    def parse_comparison(self) -> object:
        left = self.parse_additive()
        while True:
            tok = self.peek()
            if tok.kind == "op" and tok.value in _COMPARISONS:
                self.advance()
                op = "!=" if tok.value == "<>" else tok.value
                left = ast.Binary(op, left, self.parse_additive())
                continue
            if self.accept_kw("IS"):
                negated = self.accept_kw("NOT")
                self.expect_kw("NULL")
                left = ast.IsNull(left, negated)
                continue
            if tok.kind == "keyword" and tok.value == "NOT" and self.peek(1).kind == "keyword" and self.peek(1).value in ("IN", "BETWEEN", "LIKE"):
                self.advance()
                left = self.parse_predicate(left, negated=True)
                continue
            if tok.kind == "keyword" and tok.value in ("IN", "BETWEEN", "LIKE"):
                left = self.parse_predicate(left, negated=False)
                continue
            return left

    def parse_predicate(self, left: object, negated: bool) -> object:
        if self.accept_kw("IN"):
            self.expect_op("(")
            if self.at_kw("SELECT"):
                select = self.parse_query()
                self.expect_op(")")
                return ast.InSubquery(left, select, negated)
            items = [self.parse_expr()]
            while self.accept_op(","):
                items.append(self.parse_expr())
            self.expect_op(")")
            return ast.InList(left, items, negated)
        if self.accept_kw("BETWEEN"):
            low = self.parse_additive()
            self.expect_kw("AND")
            high = self.parse_additive()
            return ast.Between(left, low, high, negated)
        if self.accept_kw("LIKE"):
            pattern = self.parse_additive()
            return ast.Like(left, pattern, negated)
        self.fail("expected IN, BETWEEN or LIKE")

    def parse_additive(self) -> object:
        left = self.parse_multiplicative()
        while self.at_op("+", "-"):
            op = self.advance().value
            left = ast.Binary(op, left, self.parse_multiplicative())
        return left

    def parse_multiplicative(self) -> object:
        left = self.parse_unary()
        while self.at_op("*", "/", "%"):
            op = self.advance().value
            left = ast.Binary(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> object:
        if self.at_op("-", "+"):
            op = self.advance().value
            return ast.Unary(op, self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> object:
        tok = self.peek()
        if tok.kind == "int":
            self.advance()
            return ast.Literal(int(tok.value))
        if tok.kind == "float":
            self.advance()
            return ast.Literal(float(tok.value))
        if tok.kind == "string":
            self.advance()
            return ast.Literal(tok.value)
        if tok.kind == "keyword":
            if tok.value == "NULL":
                self.advance()
                return ast.Literal(None)
            if tok.value == "TRUE":
                self.advance()
                return ast.Literal(True)
            if tok.value == "FALSE":
                self.advance()
                return ast.Literal(False)
            if tok.value == "CASE":
                return self.parse_case()
            if tok.value == "EXISTS":
                self.advance()
                self.expect_op("(")
                select = self.parse_query()
                self.expect_op(")")
                return ast.Exists(select)
            self.fail("unexpected keyword in expression")
        if tok.kind == "op" and tok.value == "(":
            self.advance()
            if self.at_kw("SELECT"):
                select = self.parse_query()
                self.expect_op(")")
                return ast.Subquery(select)
            expr = self.parse_expr()
            self.expect_op(")")
            return expr
        if tok.kind == "ident":
            self.advance()
            name = tok.value
            if self.accept_op("("):
                distinct = self.accept_kw("DISTINCT")
                if self.at_op("*"):
                    self.advance()
                    self.expect_op(")")
                    return ast.Func(name, [], distinct=False, star=True)
                args: list[object] = []
                if not self.at_op(")"):
                    args.append(self.parse_expr())
                    while self.accept_op(","):
                        args.append(self.parse_expr())
                self.expect_op(")")
                return ast.Func(name, args, distinct=distinct)
            if self.accept_op("."):
                col = self.expect_ident("column name")
                return ast.Column(name, col)
            return ast.Column(None, name)
        self.fail("unexpected token in expression")

    def parse_case(self) -> ast.Case:
        self.expect_kw("CASE")
        operand = None
        if not self.at_kw("WHEN"):
            operand = self.parse_expr()
        whens: list[tuple[object, object]] = []
        while self.accept_kw("WHEN"):
            cond = self.parse_expr()
            self.expect_kw("THEN")
            result = self.parse_expr()
            whens.append((cond, result))
        if not whens:
            self.fail("CASE requires at least one WHEN")
        else_ = None
        if self.accept_kw("ELSE"):
            else_ = self.parse_expr()
        self.expect_kw("END")
        return ast.Case(operand, whens, else_)


def parse_sql(sql: str) -> object:
    """Parse exactly one SQL statement."""
    parser = Parser(sql)
    stmt = parser.parse_statement()
    if parser.peek().kind != "eof":
        parser.fail("unexpected trailing input")
    return stmt


def parse_script(sql: str) -> list[object]:
    """Parse zero or more ``;``-separated statements."""
    return Parser(sql).parse_script()


def is_complete(sql: str) -> bool:
    """True when ``sql`` ends with ``;`` outside of strings/comments."""
    try:
        tokens = tokenize(sql)
    except ParseError:
        return False
    return any(t.kind == "op" and t.value == ";" for t in tokens[:-1]) or sql.rstrip().endswith(";")
