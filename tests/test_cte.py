"""Tests for ``WITH`` (common table expressions)."""

import unittest

from quarry import ast_nodes as ast
from quarry.database import Database
from quarry.errors import BinderError, ParseError
from quarry.parser import parse_sql


class CteBase(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.db.execute("CREATE TABLE emp (id INT PRIMARY KEY, name TEXT, dept INT, salary INT)")
        self.db.execute(
            "INSERT INTO emp VALUES (1, 'alice', 1, 100), (2, 'bob', 1, 200), (3, 'carol', 2, 300)"
        )

    def tearDown(self):
        self.db.close()

    def q(self, sql):
        return self.db.execute(sql).rows


class CteQueryTests(CteBase):
    def test_single_cte(self):
        rows = self.q("WITH rich AS (SELECT name, salary FROM emp WHERE salary > 150) SELECT * FROM rich ORDER BY salary")
        self.assertEqual(rows, [("bob", 200), ("carol", 300)])

    def test_cte_with_aggregate_and_tail(self):
        rows = self.q(
            "WITH totals AS (SELECT dept, SUM(salary) AS payroll FROM emp GROUP BY dept) "
            "SELECT * FROM totals ORDER BY payroll DESC LIMIT 1"
        )
        self.assertEqual(rows, [(1, 300)])

    def test_multiple_ctes_reference_earlier_ones(self):
        rows = self.q(
            "WITH a AS (SELECT id, dept, salary FROM emp WHERE salary >= 200), "
            "b AS (SELECT dept, COUNT(*) AS n, SUM(salary) AS total FROM a GROUP BY dept) "
            "SELECT dept, n, total FROM b ORDER BY dept"
        )
        self.assertEqual(rows, [(1, 1, 200), (2, 1, 300)])

    def test_cte_used_twice_in_a_join(self):
        rows = self.q(
            "WITH c AS (SELECT id, dept FROM emp) "
            "SELECT l.id, r.id FROM c l JOIN c r ON l.dept = r.dept AND l.id < r.id"
        )
        self.assertEqual(rows, [(1, 2)])

    def test_cte_with_alias_and_qualified_columns(self):
        rows = self.q("WITH c AS (SELECT id, name FROM emp) SELECT c2.name FROM c c2 WHERE c2.id = 3")
        self.assertEqual(rows, [("carol",)])

    def test_cte_is_visible_inside_a_subquery(self):
        rows = self.q("WITH c AS (SELECT id, dept FROM emp) SELECT COUNT(*) FROM c WHERE id IN (SELECT id FROM c)")
        self.assertEqual(rows, [(3,)])

    def test_cte_shadows_a_table_of_the_same_name(self):
        rows = self.q("WITH emp AS (SELECT 99 AS id) SELECT id FROM emp")
        self.assertEqual(rows, [(99,)])

    def test_cte_then_union(self):
        rows = self.q("WITH c AS (SELECT id FROM emp WHERE dept = 1) SELECT id FROM c UNION SELECT 42 ORDER BY 1")
        self.assertEqual(rows, [(1,), (2,), (42,)])

    def test_cte_body_can_reference_the_base_table_twice(self):
        rows = self.q(
            "WITH pairs AS (SELECT a.id AS lo, b.id AS hi FROM emp a JOIN emp b ON a.id = b.id) "
            "SELECT COUNT(*) FROM pairs"
        )
        self.assertEqual(rows, [(3,)])

    def test_explain_with_cte(self):
        text = self.db.execute("EXPLAIN WITH c AS (SELECT id FROM emp) SELECT * FROM c").rows[0][0]
        self.assertIn("SubqueryScan", text)


class CteErrorTests(CteBase):
    def test_forward_reference_is_unknown(self):
        with self.assertRaises(BinderError) as ctx:
            self.db.execute("WITH b AS (SELECT * FROM a), a AS (SELECT 1 AS x) SELECT * FROM b")
        self.assertIn("no such table: a", str(ctx.exception))

    def test_duplicate_cte_name(self):
        with self.assertRaises(BinderError) as ctx:
            self.db.execute("WITH c AS (SELECT 1), c AS (SELECT 2) SELECT * FROM c")
        self.assertIn("specified more than once", str(ctx.exception))

    def test_unknown_cte_reference(self):
        with self.assertRaises(BinderError) as ctx:
            self.db.execute("WITH c AS (SELECT 1) SELECT * FROM nope")
        self.assertIn("no such table: nope", str(ctx.exception))

    def test_recursive_is_rejected_with_position(self):
        with self.assertRaises(ParseError) as ctx:
            parse_sql("WITH RECURSIVE c AS (SELECT 1) SELECT * FROM c")
        msg = str(ctx.exception)
        self.assertIn("RECURSIVE is not supported", msg)
        self.assertIn("line 1", msg)

    def test_column_list_is_rejected_with_position(self):
        with self.assertRaises(ParseError) as ctx:
            parse_sql("WITH c (x) AS (SELECT 1) SELECT * FROM c")
        msg = str(ctx.exception)
        self.assertIn("column list", msg)
        self.assertIn("column 8", msg)

    def test_missing_as_keyword(self):
        with self.assertRaises(ParseError):
            parse_sql("WITH c (SELECT 1) SELECT * FROM c")

    def test_unterminated_cte_body(self):
        with self.assertRaises(ParseError):
            parse_sql("WITH c AS (SELECT 1 SELECT * FROM c")


class CteParserTests(unittest.TestCase):
    def test_parse_single_cte(self):
        stmt = parse_sql("WITH c AS (SELECT a FROM t) SELECT * FROM c")
        self.assertIsInstance(stmt, ast.With)
        self.assertEqual([c.name for c in stmt.ctes], ["c"])
        self.assertIsInstance(stmt.ctes[0].select, ast.Select)
        self.assertIsInstance(stmt.query, ast.Select)

    def test_parse_multiple_ctes(self):
        stmt = parse_sql("WITH a AS (SELECT 1 AS x), b AS (SELECT x FROM a) SELECT * FROM b")
        self.assertEqual([c.name for c in stmt.ctes], ["a", "b"])

    def test_parse_with_union_query(self):
        stmt = parse_sql("WITH c AS (SELECT 1 AS x) SELECT x FROM c UNION SELECT 2")
        self.assertIsInstance(stmt.query, ast.Union)

    def test_explain_wraps_a_with_query(self):
        stmt = parse_sql("EXPLAIN WITH c AS (SELECT 1 AS x) SELECT * FROM c")
        self.assertIsInstance(stmt, ast.Explain)
        self.assertIsInstance(stmt.stmt, ast.With)


if __name__ == "__main__":
    unittest.main()
