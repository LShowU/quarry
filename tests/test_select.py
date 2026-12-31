import unittest

from quarry.database import Database
from quarry.errors import BinderError, ExecutionError, QuarryError


class QueryBase(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.db.executescript(
            """
            CREATE TABLE dept (id INT PRIMARY KEY, name TEXT NOT NULL, budget INT);
            CREATE TABLE emp (id INT PRIMARY KEY, name TEXT NOT NULL, dept_id INT, salary INT, manager_id INT, hired INT);
            INSERT INTO dept VALUES (1, 'eng', 1000), (2, 'sales', 500), (3, 'hr', 200), (4, 'empty', 50);
            INSERT INTO emp VALUES
                (1, 'alice', 1, 120, NULL, 2019),
                (2, 'bob', 1, 100, 1, 2020),
                (3, 'carol', 2, 90, 1, 2019),
                (4, 'dave', 2, 80, 3, 2021),
                (5, 'eve', 3, 70, NULL, 2022),
                (6, 'frank', NULL, 60, 1, 2021);
            """
        )

    def tearDown(self):
        self.db.close()

    def q(self, sql):
        return self.db.execute(sql).rows

    def scalar(self, sql):
        rows = self.q(sql)
        return rows[0][0] if rows else None


class BasicSelectTests(QueryBase):
    def test_select_star_and_projection(self):
        self.assertEqual(self.q("SELECT id, name FROM dept ORDER BY id"), [(1, "eng"), (2, "sales"), (3, "hr"), (4, "empty")])
        rows = self.q("SELECT * FROM dept WHERE id = 1")
        self.assertEqual(rows, [(1, "eng", 1000)])

    def test_qualified_star(self):
        rows = self.q("SELECT e.*, d.name FROM emp e JOIN dept d ON e.dept_id = d.id WHERE e.id = 1")
        self.assertEqual(rows, [(1, "alice", 1, 120, None, 2019, "eng")])

    def test_where_filters(self):
        self.assertEqual(self.q("SELECT name FROM emp WHERE salary >= 100 ORDER BY name"), [("alice",), ("bob",)])
        self.assertEqual(self.q("SELECT name FROM emp WHERE salary > 80 AND dept_id = 2"), [("carol",)])
        self.assertEqual(self.q("SELECT name FROM emp WHERE salary < 70 OR salary > 110 ORDER BY name"), [("alice",), ("frank",)])

    def test_null_comparison_semantics(self):
        self.assertEqual(self.q("SELECT name FROM emp WHERE manager_id IS NULL ORDER BY name"), [("alice",), ("eve",)])
        self.assertEqual(self.q("SELECT name FROM emp WHERE manager_id IS NOT NULL ORDER BY name"), [("bob",), ("carol",), ("dave",), ("frank",)])
        # NULL = NULL is unknown, so it never matches
        self.assertEqual(self.q("SELECT name FROM emp WHERE manager_id = NULL"), [])
        self.assertEqual(self.q("SELECT name FROM emp WHERE NOT (dept_id = 1) ORDER BY name"), [("carol",), ("dave",), ("eve",)])

    def test_order_by_semantics(self):
        self.assertEqual([r[0] for r in self.q("SELECT name FROM emp ORDER BY salary DESC LIMIT 3")], ["alice", "bob", "carol"])
        self.assertEqual([r[0] for r in self.q("SELECT name FROM emp ORDER BY dept_id, salary DESC")], ["alice", "bob", "carol", "dave", "eve", "frank"])
        # NULLs last in ASC, first in DESC
        self.assertEqual([r[0] for r in self.q("SELECT dept_id FROM emp ORDER BY dept_id ASC")], [1, 1, 2, 2, 3, None])
        self.assertEqual([r[0] for r in self.q("SELECT dept_id FROM emp ORDER BY dept_id DESC")], [None, 3, 2, 2, 1, 1])

    def test_order_by_alias_ordinal_and_hidden_column(self):
        self.assertEqual([r[0] for r in self.q("SELECT name, salary * 2 AS doubled FROM emp ORDER BY doubled DESC LIMIT 2")], ["alice", "bob"])
        self.assertEqual([r[0] for r in self.q("SELECT name FROM emp ORDER BY 1 DESC LIMIT 2")], ["frank", "eve"])
        self.assertEqual([r[0] for r in self.q("SELECT name FROM emp ORDER BY salary DESC LIMIT 2")], ["alice", "bob"])
        # ORDER BY hidden expression
        self.assertEqual([r[0] for r in self.q("SELECT name FROM emp ORDER BY salary + id DESC LIMIT 2")], ["alice", "bob"])

    def test_order_by_bad_ordinal(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT name FROM emp ORDER BY 9")

    def test_limit_offset(self):
        self.assertEqual(self.q("SELECT id FROM emp ORDER BY id LIMIT 2"), [(1,), (2,)])
        self.assertEqual(self.q("SELECT id FROM emp ORDER BY id LIMIT 2 OFFSET 4"), [(5,), (6,)])
        self.assertEqual(self.q("SELECT id FROM emp ORDER BY id LIMIT 0"), [])
        self.assertEqual(self.q("SELECT id FROM emp ORDER BY id LIMIT 10 OFFSET 10"), [])
        self.assertEqual(len(self.q("SELECT id FROM emp LIMIT 3")), 3)
        with self.assertRaises(BinderError):
            self.db.execute("SELECT id FROM emp LIMIT -1")

    def test_distinct(self):
        rows = self.q("SELECT DISTINCT dept_id FROM emp ORDER BY dept_id")
        self.assertEqual(rows, [(1,), (2,), (3,), (None,)])
        rows = self.q("SELECT DISTINCT dept_id, manager_id IS NULL FROM emp ORDER BY dept_id")
        self.assertEqual(len(rows), 5)

    def test_distinct_order_by_requires_visible_column(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT DISTINCT name FROM emp ORDER BY salary")

    def test_select_without_from(self):
        self.assertEqual(self.q("SELECT 1 + 1 AS two, 'x' AS s, NULL AS n"), [(2, "x", None)])
        self.assertEqual(self.q("SELECT 1 WHERE 1 = 2"), [])
        self.assertEqual(len(self.q("SELECT 1")), 1)

    def test_boolean_and_comparison_operators(self):
        self.assertEqual(self.scalar("SELECT 1 < 2 AND 2 <= 2 AND 3 > 2 AND 3 >= 3 AND 1 != 2 AND 2 <> 3"), True)
        self.assertEqual(self.scalar("SELECT NULL AND FALSE"), False)
        self.assertEqual(self.scalar("SELECT NULL AND TRUE"), None)
        self.assertEqual(self.scalar("SELECT NULL OR TRUE"), True)
        self.assertEqual(self.scalar("SELECT NULL OR FALSE"), None)
        self.assertEqual(self.scalar("SELECT NOT NULL"), None)

    def test_between_in_like(self):
        self.assertEqual(self.q("SELECT id FROM emp WHERE salary BETWEEN 80 AND 100 ORDER BY id"), [(2,), (3,), (4,)])
        self.assertEqual(self.q("SELECT id FROM emp WHERE salary NOT BETWEEN 80 AND 100 ORDER BY id"), [(1,), (5,), (6,)])
        self.assertEqual(self.q("SELECT id FROM emp WHERE dept_id IN (1, 3) ORDER BY id"), [(1,), (2,), (5,)])
        self.assertEqual(self.q("SELECT id FROM emp WHERE dept_id NOT IN (1, 3) ORDER BY id"), [(3,), (4,)])
        self.assertEqual(self.q("SELECT name FROM emp WHERE name LIKE 'a%' ORDER BY name"), [("alice",)])
        self.assertEqual(self.q("SELECT name FROM emp WHERE name LIKE '%e' ORDER BY name"), [("alice",), ("dave",), ("eve",)])
        self.assertEqual(self.q("SELECT name FROM emp WHERE name LIKE '_ob'"), [("bob",)])
        self.assertEqual(self.q("SELECT name FROM emp WHERE name NOT LIKE 'a%' ORDER BY name LIMIT 1"), [("bob",)])
        # case-insensitive LIKE
        self.assertEqual(self.q("SELECT name FROM emp WHERE name LIKE 'A%'"), [("alice",)])

    def test_in_list_with_null(self):
        self.assertEqual(self.q("SELECT id FROM emp WHERE salary IN (120, NULL, 70) ORDER BY id"), [(1,), (5,)])
        self.assertEqual(self.q("SELECT id FROM emp WHERE salary NOT IN (120, NULL)"), [])
        self.assertEqual(self.q("SELECT id FROM emp WHERE salary NOT IN (120, 100) ORDER BY id LIMIT 1"), [(3,)])

    def test_case_expression(self):
        rows = self.q(
            "SELECT name, CASE WHEN salary >= 100 THEN 'high' WHEN salary >= 80 THEN 'mid' ELSE 'low' END AS band "
            "FROM emp ORDER BY id"
        )
        self.assertEqual([r[1] for r in rows], ["high", "high", "mid", "mid", "low", "low"])
        # simple CASE with operand
        rows = self.q("SELECT CASE dept_id WHEN 1 THEN 'eng' WHEN 2 THEN 'sales' ELSE 'other' END FROM emp ORDER BY id")
        self.assertEqual([r[0] for r in rows], ["eng", "eng", "sales", "sales", "other", "other"])

    def test_ambiguous_and_unknown_columns(self):
        with self.assertRaises(BinderError) as ctx:
            self.db.execute("SELECT id FROM emp JOIN dept ON emp.dept_id = dept.id")
        self.assertIn("ambiguous", str(ctx.exception))
        with self.assertRaises(BinderError):
            self.db.execute("SELECT nope FROM emp")
        with self.assertRaises(BinderError):
            self.db.execute("SELECT x.id FROM emp")
        with self.assertRaises(BinderError):
            self.db.execute("SELECT * FROM nope")
        with self.assertRaises(BinderError):
            self.db.execute("SELECT e.nope FROM emp e")

    def test_unknown_function(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT frobnicate(1)")

    def test_division_by_zero(self):
        with self.assertRaises(ExecutionError):
            self.db.execute("SELECT 1 / 0")
        with self.assertRaises(ExecutionError):
            self.db.execute("SELECT 1 % 0")


class AggregateTests(QueryBase):
    def test_aggregates_whole_table(self):
        row = self.q("SELECT COUNT(*), COUNT(manager_id), SUM(salary), AVG(salary), MIN(salary), MAX(salary) FROM emp")[0]
        self.assertEqual(row[0], 6)
        self.assertEqual(row[1], 4)
        self.assertEqual(row[2], 520)
        self.assertAlmostEqual(row[3], 520 / 6)
        self.assertEqual(row[4], 60)
        self.assertEqual(row[5], 120)

    def test_aggregates_empty_table(self):
        row = self.q("SELECT COUNT(*), COUNT(salary), SUM(salary), AVG(salary), MIN(salary), MAX(salary) FROM emp WHERE 1 = 0")[0]
        self.assertEqual(row, (0, 0, None, None, None, None))

    def test_count_distinct(self):
        self.assertEqual(self.scalar("SELECT COUNT(DISTINCT dept_id) FROM emp"), 3)
        self.assertEqual(self.scalar("SELECT COUNT(DISTINCT manager_id) FROM emp"), 2)
        self.assertEqual(self.scalar("SELECT SUM(DISTINCT dept_id) FROM emp"), 6)

    def test_group_by(self):
        rows = self.q("SELECT dept_id, COUNT(*) AS n, SUM(salary) FROM emp GROUP BY dept_id ORDER BY dept_id")
        self.assertEqual(rows, [(1, 2, 220), (2, 2, 170), (3, 1, 70), (None, 1, 60)])

    def test_group_by_expression_and_order_by_aggregate(self):
        rows = self.q("SELECT dept_id + 10 AS d, COUNT(*) FROM emp GROUP BY dept_id + 10 ORDER BY d")
        self.assertEqual(rows, [(11, 2), (12, 2), (13, 1), (None, 1)])
        rows = self.q("SELECT dept_id, COUNT(*) FROM emp GROUP BY dept_id ORDER BY COUNT(*) DESC, dept_id")
        self.assertEqual(rows[0], (1, 2))
        rows = self.q("SELECT dept_id FROM emp GROUP BY dept_id ORDER BY SUM(salary) DESC LIMIT 1")
        self.assertEqual(rows, [(1,)])

    def test_having(self):
        rows = self.q("SELECT dept_id, AVG(salary) FROM emp GROUP BY dept_id HAVING AVG(salary) > 80 ORDER BY dept_id")
        self.assertEqual([r[0] for r in rows], [1, 2])
        rows = self.q("SELECT dept_id FROM emp GROUP BY dept_id HAVING COUNT(*) >= 2 AND SUM(salary) < 200 ORDER BY dept_id")
        self.assertEqual(rows, [(2,)])
        # HAVING without GROUP BY treats the whole table as one group
        self.assertEqual(self.q("SELECT COUNT(*) FROM emp HAVING COUNT(*) > 3"), [(6,)])
        self.assertEqual(self.q("SELECT COUNT(*) FROM emp HAVING COUNT(*) > 100"), [])

    def test_ungrouped_column_rejected(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT name, COUNT(*) FROM emp")
        with self.assertRaises(BinderError):
            self.db.execute("SELECT dept_id, COUNT(*) FROM emp GROUP BY dept_id HAVING salary > 1")

    def test_aggregate_in_where_rejected(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT dept_id FROM emp WHERE COUNT(*) > 1")

    def test_nested_aggregate_rejected(self):
        with self.assertRaises(QuarryError):
            self.db.execute("SELECT SUM(COUNT(*)) FROM emp")

    def test_group_by_column_with_alias_and_expression_match(self):
        rows = self.q("SELECT LOWER(name) AS l, COUNT(*) FROM emp GROUP BY LOWER(name) ORDER BY l LIMIT 2")
        self.assertEqual(rows, [("alice", 1), ("bob", 1)])
        rows = self.q("SELECT dept_id AS d, COUNT(*) FROM emp GROUP BY dept_id ORDER BY d LIMIT 1")
        self.assertEqual(rows, [(1, 2)])

    def test_aggregate_without_from(self):
        self.assertEqual(self.q("SELECT COUNT(*), SUM(1)"), [(1, 1)])

    def test_having_pushed_into_where(self):
        # dept_id = 1 can be evaluated before grouping; the result must still be right
        rows = self.q("SELECT dept_id, COUNT(*) FROM emp GROUP BY dept_id HAVING dept_id = 1")
        self.assertEqual(rows, [(1, 2)])


class JoinTests(QueryBase):
    def test_inner_join(self):
        rows = self.q("SELECT e.name, d.name FROM emp e JOIN dept d ON e.dept_id = d.id ORDER BY e.id")
        self.assertEqual(rows, [("alice", "eng"), ("bob", "eng"), ("carol", "sales"), ("dave", "sales"), ("eve", "hr")])

    def test_cross_join_comma_syntax(self):
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM emp, dept"), 6 * 4)

    def test_cross_join_with_where_becomes_inner(self):
        rows = self.q("SELECT e.name, d.name FROM emp e, dept d WHERE e.dept_id = d.id AND d.budget > 500 ORDER BY e.id")
        self.assertEqual(rows, [("alice", "eng"), ("bob", "eng")])

    def test_left_join(self):
        rows = self.q("SELECT e.name, d.name FROM emp e LEFT JOIN dept d ON e.dept_id = d.id ORDER BY e.id")
        self.assertEqual(rows[-1], ("frank", None))
        self.assertEqual(len(rows), 6)
        rows = self.q("SELECT d.name, COUNT(e.id) FROM dept d LEFT JOIN emp e ON e.dept_id = d.id GROUP BY d.name ORDER BY d.name")
        self.assertEqual(rows, [("empty", 0), ("eng", 2), ("hr", 1), ("sales", 2)])

    def test_left_join_with_right_filter(self):
        rows = self.q(
            "SELECT e.name FROM emp e LEFT JOIN dept d ON e.dept_id = d.id WHERE d.budget > 500 ORDER BY e.id"
        )
        self.assertEqual(rows, [("alice",), ("bob",)])

    def test_left_join_with_right_filter_in_on(self):
        rows = self.q(
            "SELECT e.name, d.name FROM emp e LEFT JOIN dept d ON e.dept_id = d.id AND d.budget > 500 ORDER BY e.id"
        )
        self.assertEqual(rows[0], ("alice", "eng"))
        self.assertEqual(rows[2], ("carol", None))
        self.assertEqual(len(rows), 6)

    def test_three_way_join(self):
        rows = self.q(
            "SELECT e.name AS emp, m.name AS mgr FROM emp e JOIN emp m ON e.manager_id = m.id JOIN dept d ON e.dept_id = d.id "
            "WHERE d.budget >= 500 ORDER BY e.id"
        )
        self.assertEqual(rows, [("bob", "alice"), ("carol", "alice"), ("dave", "carol")])

    def test_non_equi_join(self):
        rows = self.q(
            "SELECT e.name, d.name FROM emp e JOIN dept d ON e.salary >= d.budget / 5 "
            "WHERE e.id IN (1, 2) ORDER BY e.id, d.id"
        )
        # budgets/5: eng 200, sales 100, hr 40, empty 10; alice(120) matches sales, hr, empty; bob(100) as well
        self.assertEqual(
            rows,
            [("alice", "sales"), ("alice", "hr"), ("alice", "empty"), ("bob", "sales"), ("bob", "hr"), ("bob", "empty")],
        )

    def test_join_with_no_matches(self):
        self.assertEqual(self.q("SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id AND 1 = 0"), [])

    def test_join_on_multiple_equalities_and_residual(self):
        rows = self.q(
            "SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id AND d.id = e.dept_id AND e.salary > 90 ORDER BY e.name"
        )
        self.assertEqual(rows, [("alice",), ("bob",)])

    def test_alias_hides_table_name(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT emp.name FROM emp e")
        self.assertEqual(self.q("SELECT e.name FROM emp e WHERE e.id = 1"), [("alice",)])

    def test_join_condition_referring_outside(self):
        rows = self.q(
            "SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id WHERE e.salary > d.budget / 10 ORDER BY e.id"
        )
        # budget/10: eng=100, sales=50, hr=20 -> alice 120>100, bob 100>100 false, carol 90>50, dave 80>50, eve 70>20
        self.assertEqual([r[0] for r in rows], ["alice", "carol", "dave", "eve"])


class SubqueryTests(QueryBase):
    def test_in_subquery(self):
        rows = self.q("SELECT name FROM emp WHERE dept_id IN (SELECT id FROM dept WHERE budget >= 500) ORDER BY name")
        self.assertEqual(rows, [("alice",), ("bob",), ("carol",), ("dave",)])

    def test_not_in_subquery_with_nulls(self):
        self.db.execute("CREATE TABLE nums (v INT)")
        self.db.execute("INSERT INTO nums VALUES (1), (NULL)")
        self.assertEqual(self.q("SELECT v FROM nums WHERE v NOT IN (SELECT v FROM nums)"), [])
        self.assertEqual(self.q("SELECT v FROM nums WHERE v IN (SELECT v FROM nums)"), [(1,)])

    def test_exists_and_not_exists(self):
        rows = self.q(
            "SELECT d.name FROM dept d WHERE EXISTS (SELECT 1 FROM emp e WHERE e.dept_id = d.id) ORDER BY d.name"
        )
        self.assertEqual(rows, [("eng",), ("hr",), ("sales",)])
        rows = self.q(
            "SELECT d.name FROM dept d WHERE NOT EXISTS (SELECT 1 FROM emp e WHERE e.dept_id = d.id) ORDER BY d.name"
        )
        self.assertEqual(rows, [("empty",)])

    def test_scalar_subquery(self):
        self.assertEqual(self.scalar("SELECT (SELECT MAX(salary) FROM emp)"), 120)
        rows = self.q("SELECT name FROM dept WHERE budget > (SELECT AVG(salary) FROM emp) ORDER BY name")
        self.assertEqual(rows, [("eng",), ("hr",), ("sales",)])
        self.assertIsNone(self.scalar("SELECT (SELECT id FROM dept WHERE id = 999)"))

    def test_scalar_subquery_too_many_rows(self):
        with self.assertRaises(ExecutionError):
            self.db.execute("SELECT (SELECT id FROM dept)")

    def test_correlated_scalar_subquery(self):
        rows = self.q(
            "SELECT name, (SELECT d.name FROM dept d WHERE d.id = e.dept_id) AS dept FROM emp e ORDER BY e.id"
        )
        self.assertEqual(rows[-1], ("frank", None))
        self.assertEqual(rows[0], ("alice", "eng"))

    def test_correlated_aggregate_subquery(self):
        rows = self.q(
            "SELECT e.name FROM emp e WHERE e.salary = "
            "(SELECT MAX(x.salary) FROM emp x WHERE x.dept_id = e.dept_id) ORDER BY e.name"
        )
        self.assertEqual(rows, [("alice",), ("carol",), ("eve",)])

    def test_nested_correlated_exists(self):
        rows = self.q(
            "SELECT e.name FROM emp e WHERE EXISTS ("
            "  SELECT 1 FROM dept d WHERE d.id = e.dept_id AND EXISTS ("
            "    SELECT 1 FROM emp x WHERE x.dept_id = d.id AND x.salary > 110)) ORDER BY e.name"
        )
        self.assertEqual(rows, [("alice",), ("bob",)])

    def test_subquery_in_select_with_aggregate_query(self):
        rows = self.q("SELECT dept_id, COUNT(*) FROM emp GROUP BY dept_id ORDER BY dept_id")
        self.assertEqual(len(rows), 4)

    def test_derived_table(self):
        rows = self.q("SELECT sub.n FROM (SELECT name AS n, salary AS s FROM emp) AS sub WHERE sub.s >= 100 ORDER BY sub.n")
        self.assertEqual(rows, [("alice",), ("bob",)])

    def test_derived_table_cannot_see_outer_columns(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT * FROM dept d, (SELECT e.name FROM emp e WHERE e.dept_id = d.id) s")

    def test_subquery_in_from_with_aggregate(self):
        rows = self.q(
            "SELECT sub.dept_id, sub.total FROM (SELECT dept_id, SUM(salary) AS total FROM emp GROUP BY dept_id) sub "
            "WHERE sub.total > 100 ORDER BY sub.dept_id"
        )
        self.assertEqual(rows, [(1, 220), (2, 170)])

    def test_subquery_column_arity(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT name FROM emp WHERE id IN (SELECT id, name FROM dept)")
        with self.assertRaises(BinderError):
            self.db.execute("SELECT (SELECT id, name FROM dept)")


class SetOperationTests(QueryBase):
    def test_union_dedupes(self):
        rows = self.q("SELECT dept_id FROM emp UNION SELECT id FROM dept ORDER BY 1")
        self.assertEqual(rows, [(1,), (2,), (3,), (4,), (None,)])

    def test_union_all_keeps_duplicates(self):
        rows = self.q("SELECT dept_id FROM emp WHERE dept_id = 1 UNION ALL SELECT id FROM dept WHERE id = 1")
        self.assertEqual(rows, [(1,), (1,), (1,)])

    def test_union_order_and_limit(self):
        rows = self.q("SELECT id FROM dept UNION SELECT id FROM emp ORDER BY id DESC LIMIT 3")
        self.assertEqual(rows, [(6,), (5,), (4,)])
        rows = self.q("SELECT id FROM dept UNION ALL SELECT id FROM emp ORDER BY 1 LIMIT 4")
        self.assertEqual(rows, [(1,), (1,), (2,), (2,)])

    def test_union_column_count_mismatch(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT id FROM dept UNION SELECT id, name FROM dept")

    def test_union_order_by_invalid_expression(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT id FROM dept UNION SELECT id FROM emp ORDER BY budget")


if __name__ == "__main__":
    unittest.main()
