import unittest

from quarry import ast_nodes as ast
from quarry.errors import ParseError
from quarry.lexer import tokenize
from quarry.parser import is_complete, parse_script, parse_sql


class LexerTests(unittest.TestCase):
    def test_keywords_and_identifiers(self):
        toks = tokenize("SELECT Name, COUNT(*) FrOm t")
        kinds = [(t.kind, t.value) for t in toks]
        self.assertEqual(
            kinds,
            [
                ("keyword", "SELECT"),
                ("ident", "name"),
                ("op", ","),
                ("ident", "count"),
                ("op", "("),
                ("op", "*"),
                ("op", ")"),
                ("keyword", "FROM"),
                ("ident", "t"),
                ("eof", ""),
            ],
        )

    def test_identifier_case_is_folded_but_quoted_preserved(self):
        toks = tokenize('SELECT MixedCase, "KeepCase" FROM T')
        values = [t.value for t in toks]
        self.assertIn("mixedcase", values)
        self.assertIn("KeepCase", values)
        self.assertEqual(toks[-2].value, "t")

    def test_number_literals(self):
        toks = tokenize("1 3.14 .5 1e3 1.5e-2")
        kinds = [(t.kind, t.value) for t in toks[:-1]]
        self.assertEqual(
            kinds,
            [("int", "1"), ("float", "3.14"), ("float", ".5"), ("float", "1e3"), ("float", "1.5e-2")],
        )

    def test_string_escapes(self):
        toks = tokenize("'it''s' 'a b'")
        self.assertEqual([t.value for t in toks[:-1]], ["it's", "a b"])

    def test_comments_are_skipped(self):
        toks = tokenize("SELECT 1 -- trailing\n /* block\n comment */ + 2")
        values = [t.value for t in toks[:-1]]
        self.assertEqual(values, ["SELECT", "1", "+", "2"])

    def test_two_char_operators(self):
        toks = tokenize("a <= b <> c != d >= e")
        ops = [t.value for t in toks if t.kind == "op"]
        self.assertEqual(ops, ["<=", "<>", "!=", ">="])

    def test_unterminated_string_reports_position(self):
        with self.assertRaises(ParseError) as ctx:
            tokenize("SELECT 'abc")
        self.assertIn("unterminated string", str(ctx.exception))

    def test_unexpected_character(self):
        with self.assertRaises(ParseError):
            tokenize("SELECT #")

    def test_unterminated_block_comment(self):
        with self.assertRaises(ParseError):
            tokenize("SELECT 1 /* oops")


class ParserTests(unittest.TestCase):
    def test_create_table_with_constraints(self):
        stmt = parse_sql(
            "CREATE TABLE IF NOT EXISTS users (id INT PRIMARY KEY, name TEXT NOT NULL DEFAULT 'anon', "
            "score REAL UNIQUE, active BOOL)"
        )
        self.assertIsInstance(stmt, ast.CreateTable)
        self.assertTrue(stmt.if_not_exists)
        self.assertEqual(stmt.name, "users")
        cols = stmt.columns
        self.assertEqual([c.name for c in cols], ["id", "name", "score", "active"])
        self.assertTrue(cols[0].primary_key)
        self.assertTrue(cols[0].not_null)
        self.assertTrue(cols[1].not_null)
        self.assertEqual(cols[1].default.value, "anon")
        self.assertTrue(cols[2].unique)
        self.assertFalse(cols[3].not_null)

    def test_create_index(self):
        stmt = parse_sql("CREATE UNIQUE INDEX idx_email ON users (score)")
        self.assertEqual((stmt.name, stmt.table, stmt.column, stmt.unique), ("idx_email", "users", "score", True))

    def test_insert_multi_row(self):
        stmt = parse_sql("INSERT INTO t (a, b) VALUES (1, 'x'), (2, 'y')")
        self.assertEqual(stmt.columns, ["a", "b"])
        self.assertEqual(len(stmt.rows), 2)
        self.assertEqual(stmt.rows[1][1].value, "y")

    def test_insert_select(self):
        stmt = parse_sql("INSERT INTO t (a, b) SELECT x, y FROM u WHERE z > 1")
        self.assertEqual(stmt.columns, ["a", "b"])
        self.assertIsNone(stmt.rows)
        self.assertIsInstance(stmt.query, ast.Select)
        stmt = parse_sql("INSERT INTO t SELECT * FROM u ORDER BY 1 LIMIT 2")
        self.assertIsNone(stmt.columns)
        self.assertEqual(stmt.query.limit.value, 2)

    def test_insert_select_requires_a_query(self):
        with self.assertRaises(ParseError):
            parse_sql("INSERT INTO t SELECT")
        with self.assertRaises(ParseError):
            parse_sql("INSERT INTO t (a) VALUES SELECT 1")

    def test_update_and_delete(self):
        upd = parse_sql("UPDATE t SET a = a + 1, b = 'z' WHERE id = 3")
        self.assertEqual([c for c, _ in upd.assignments], ["a", "b"])
        self.assertIsInstance(upd.where, ast.Binary)
        dele = parse_sql("DELETE FROM t WHERE a IS NULL")
        self.assertIsInstance(dele.where, ast.IsNull)

    def test_select_full_clause_set(self):
        q = parse_sql(
            "SELECT DISTINCT a.id, COUNT(*) AS n FROM a LEFT JOIN b ON a.id = b.a_id "
            "WHERE a.x > 1 GROUP BY a.id HAVING COUNT(*) > 2 ORDER BY n DESC LIMIT 5 OFFSET 1"
        )
        self.assertTrue(q.distinct)
        self.assertEqual(len(q.items), 2)
        self.assertEqual(q.items[1].alias, "n")
        self.assertEqual(q.source.kind, "LEFT")
        self.assertEqual(len(q.group_by), 1)
        self.assertIsNotNone(q.having)
        self.assertEqual(q.order_by[0].desc, True)
        self.assertEqual(q.limit.value, 5)
        self.assertEqual(q.offset.value, 1)

    def test_expression_precedence(self):
        q = parse_sql("SELECT 1 + 2 * 3 = 7 AND NOT 1 = 2 OR FALSE")
        # ((1 + (2*3)) = 7 AND (NOT (1 = 2))) OR FALSE
        self.assertIsInstance(q.items[0].expr, ast.Binary)
        self.assertEqual(q.items[0].expr.op, "OR")

    def test_between_in_like_is_null(self):
        q = parse_sql("SELECT * FROM t WHERE a BETWEEN 1 AND 5 AND b IN (1, 2) AND c NOT LIKE 'x%' OR d IS NOT NULL")
        s = str([type(n).__name__ for n in (q.where.left.left.left, q.where.left.left.right, q.where.left.right, q.where.right)])
        self.assertIn("IsNull", s)

    def test_in_subquery(self):
        q = parse_sql("SELECT * FROM t WHERE id IN (SELECT id FROM u)")
        self.assertIsInstance(q.where, ast.InSubquery)

    def test_exists_and_scalar_subquery(self):
        q = parse_sql("SELECT (SELECT MAX(x) FROM u) AS m FROM t WHERE EXISTS (SELECT 1 FROM v)")
        self.assertIsInstance(q.items[0].expr, ast.Subquery)
        self.assertIsInstance(q.where, ast.Exists)

    def test_case_expression(self):
        q = parse_sql("SELECT CASE WHEN a = 1 THEN 'one' WHEN a = 2 THEN 'two' ELSE 'many' END FROM t")
        case = q.items[0].expr
        self.assertEqual(len(case.whens), 2)
        self.assertIsNotNone(case.else_)

    def test_star_and_qualified_star(self):
        q = parse_sql("SELECT *, t.* FROM t")
        self.assertIsInstance(q.items[0].expr, ast.Star)
        self.assertEqual(q.items[1].expr.table, "t")

    def test_union_and_tail(self):
        q = parse_sql("SELECT a FROM t UNION ALL SELECT b FROM u ORDER BY 1 DESC LIMIT 3")
        self.assertIsInstance(q, ast.Union)
        self.assertTrue(q.all)
        self.assertEqual(len(q.order_by), 1)
        self.assertEqual(q.limit.value, 3)

    def test_explain_wraps_statement(self):
        stmt = parse_sql("EXPLAIN ANALYZE SELECT * FROM t")
        self.assertIsInstance(stmt, ast.Explain)
        self.assertTrue(stmt.analyze)

    def test_transaction_statements(self):
        self.assertIsInstance(parse_sql("BEGIN"), ast.Begin)
        self.assertIsInstance(parse_sql("COMMIT"), ast.Commit)
        self.assertIsInstance(parse_sql("ROLLBACK"), ast.Rollback)

    def test_soft_keywords_as_column_names(self):
        stmt = parse_sql("CREATE TABLE kv (key TEXT, value TEXT, count INT, text TEXT)")
        self.assertEqual([c.name for c in stmt.columns], ["key", "value", "count", "text"])
        q = parse_sql("SELECT key, value FROM kv WHERE key = 'a'")
        self.assertEqual(q.items[0].expr.name, "key")

    def test_parse_error_has_line_and_column(self):
        with self.assertRaises(ParseError) as ctx:
            parse_sql("SELECT 1,\nFROM t")
        msg = str(ctx.exception)
        self.assertIn("line 2", msg)
        self.assertIn("column 1", msg)

    def test_trailing_garbage_rejected(self):
        with self.assertRaises(ParseError):
            parse_sql("SELECT 1 SELECT 2")

    def test_right_join_rejected(self):
        with self.assertRaises(ParseError):
            parse_sql("SELECT * FROM a RIGHT JOIN b ON a.id = b.id")

    def test_using_rejected(self):
        with self.assertRaises(ParseError):
            parse_sql("SELECT * FROM a JOIN b USING (id)")

    def test_script_splitting(self):
        stmts = parse_script("SELECT 1; INSERT INTO t VALUES (1); -- done\n")
        self.assertEqual(len(stmts), 2)
        self.assertEqual(parse_script("  ;; "), [])

    def test_is_complete(self):
        self.assertFalse(is_complete("SELECT 1"))
        self.assertTrue(is_complete("SELECT 1;"))
        self.assertFalse(is_complete("SELECT 'abc"))
        self.assertFalse(is_complete("SELECT 1 -- ; not a terminator"))


if __name__ == "__main__":
    unittest.main()
