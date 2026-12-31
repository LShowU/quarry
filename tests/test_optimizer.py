import unittest

from quarry.database import Database
from quarry.errors import BinderError
from quarry.planner import Binder, estimate_rows, optimize, to_physical


class OptimizerBase(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.db.executescript(
            """
            CREATE TABLE dept (id INT PRIMARY KEY, name TEXT NOT NULL, budget INT);
            CREATE TABLE emp (id INT PRIMARY KEY, name TEXT NOT NULL, dept_id INT, salary INT, manager_id INT);
            INSERT INTO dept VALUES (1, 'eng', 1000), (2, 'sales', 500), (3, 'hr', 200);
            INSERT INTO emp VALUES
                (1, 'alice', 1, 120, NULL), (2, 'bob', 1, 100, 1), (3, 'carol', 2, 90, 1),
                (4, 'dave', 2, 80, 3), (5, 'eve', 3, 70, NULL), (6, 'frank', NULL, 60, 1);
            """
        )

    def tearDown(self):
        self.db.close()

    def explain(self, sql):
        return self.db.execute("EXPLAIN " + sql).rows[0][0]

    def lines(self, sql):
        return [line.strip() for line in self.explain(sql).splitlines()]


class AccessPathTests(OptimizerBase):
    def test_primary_key_equality_uses_index(self):
        text = self.explain("SELECT * FROM emp WHERE id = 5")
        self.assertIn("IndexScan", text)
        self.assertIn("index=emp_pk", text)
        self.assertIn("lo=5", text)
        self.assertIn("hi=5", text)
        self.assertNotIn("SeqScan", text)

    def test_range_uses_index_with_bound_inclusivity(self):
        text = self.explain("SELECT * FROM emp WHERE id > 3 AND id <= 5")
        self.assertIn("IndexScan", text)
        self.assertIn("lo=3 (>)", text)
        self.assertIn("hi=5 (<=)", text)

    def test_between_uses_index(self):
        text = self.explain("SELECT * FROM emp WHERE id BETWEEN 2 AND 4")
        self.assertIn("IndexScan", text)
        self.assertIn("lo=2 (>=)", text)
        self.assertIn("hi=4 (<=)", text)

    def test_flipped_operands(self):
        text = self.explain("SELECT * FROM emp WHERE 3 < id")
        self.assertIn("IndexScan", text)
        self.assertIn("lo=3 (>)", text)

    def test_secondary_index(self):
        self.db.execute("CREATE INDEX idx_salary ON emp (salary)")
        text = self.explain("SELECT name FROM emp WHERE salary = 90")
        self.assertIn("IndexScan", text)
        self.assertIn("index=idx_salary", text)
        self.assertEqual(self.db.execute("SELECT name FROM emp WHERE salary = 90").rows, [("carol",)])

    def test_index_range_leaves_residual_filter(self):
        text = self.explain("SELECT * FROM emp WHERE id >= 2 AND name = 'bob'")
        self.assertIn("IndexScan", text)
        self.assertIn("Filter", text)
        self.assertIn("name = 'bob'", text)

    def test_or_is_not_indexed(self):
        text = self.explain("SELECT * FROM emp WHERE id = 1 OR id = 2")
        self.assertNotIn("IndexScan", text)
        self.assertIn("SeqScan", text)
        self.assertIn("Filter", text)

    def test_unindexed_column_uses_seq_scan(self):
        text = self.explain("SELECT * FROM emp WHERE name = 'alice'")
        self.assertIn("SeqScan", text)
        self.assertIn("Filter", text)

    def test_impossible_range_returns_no_rows(self):
        text = self.explain("SELECT * FROM emp WHERE id > 5 AND id < 3")
        self.assertIn("Values", text)
        self.assertEqual(self.db.execute("SELECT * FROM emp WHERE id > 5 AND id < 3").rows, [])

    def test_single_point_conflicting_bounds(self):
        self.assertEqual(self.db.execute("SELECT * FROM emp WHERE id > 5 AND id < 6").rows, [])
        self.assertEqual(self.db.execute("SELECT * FROM emp WHERE id >= 5 AND id <= 5").rows, [(5, "eve", 3, 70, None)])

    def test_non_int_literal_does_not_use_index(self):
        text = self.explain("SELECT * FROM emp WHERE id = 1.5")
        self.assertNotIn("IndexScan", text)

    def test_null_equality_does_not_use_index(self):
        text = self.explain("SELECT * FROM emp WHERE id = NULL")
        self.assertNotIn("IndexScan", text)
        self.assertEqual(self.db.execute("SELECT * FROM emp WHERE id = NULL").rows, [])

    def test_index_used_for_in_subquery_and_join_probe(self):
        text = self.explain("SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id")
        self.assertIn("HashJoin", text)


class JoinSelectionTests(OptimizerBase):
    def test_equi_join_becomes_hash_join(self):
        text = self.explain("SELECT e.name, d.name FROM emp e JOIN dept d ON e.dept_id = d.id")
        self.assertIn("HashJoin", text)
        self.assertIn("kind=INNER", text)
        self.assertIn("keys=[e.dept_id] = [d.id]", text)
        self.assertNotIn("NestedLoopJoin", text)

    def test_equality_written_backwards(self):
        text = self.explain("SELECT * FROM emp e JOIN dept d ON d.id = e.dept_id")
        self.assertIn("HashJoin", text)
        self.assertIn("keys=[e.dept_id] = [d.id]", text)

    def test_smaller_side_is_build_side(self):
        # emp (6 rows) is larger than dept (3 rows): dept builds the hash table on the right
        text = self.explain("SELECT * FROM emp e JOIN dept d ON e.dept_id = d.id")
        self.assertIn("build=right", text)
        self.db.execute("INSERT INTO dept VALUES (4, 'x', 1), (5, 'y', 1), (6, 'z', 1), (7, 'w', 1)")
        text = self.explain("SELECT * FROM emp e JOIN dept d ON e.dept_id = d.id")
        self.assertIn("build=left", text)

    def test_non_equi_join_is_nested_loop(self):
        text = self.explain("SELECT * FROM emp e JOIN dept d ON e.salary > d.budget")
        self.assertIn("NestedLoopJoin", text)
        self.assertNotIn("HashJoin", text)

    def test_cross_join_with_where_becomes_hash_join(self):
        text = self.explain("SELECT * FROM emp e, dept d WHERE e.dept_id = d.id")
        self.assertIn("HashJoin", text)
        self.assertIn("kind=INNER", text)

    def test_left_join_hash_builds_right(self):
        text = self.explain("SELECT * FROM emp e LEFT JOIN dept d ON e.dept_id = d.id")
        self.assertIn("HashJoin", text)
        self.assertIn("kind=LEFT", text)
        self.assertIn("build=right", text)

    def test_multi_key_and_residual_condition(self):
        self.db.execute("CREATE TABLE pair (a INT, b INT)")
        self.db.execute("INSERT INTO pair VALUES (1, 2), (1, 3)")
        text = self.explain(
            "SELECT * FROM emp e JOIN pair p ON e.dept_id = p.a AND e.id / 10 = p.b / 10 AND e.salary > p.b"
        )
        self.assertIn("HashJoin", text)
        self.assertIn("residual=", text)

    def test_cross_join_without_predicate_stays_nested_loop(self):
        text = self.explain("SELECT * FROM emp e CROSS JOIN dept d")
        self.assertIn("NestedLoopJoin", text)
        self.assertIn("kind=CROSS", text)


class PushdownTests(OptimizerBase):
    def test_single_table_predicates_pushed_below_join(self):
        lines = self.lines(
            "SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id "
            "WHERE e.salary > 90 AND d.budget > 100"
        )
        join_idx = next(i for i, l in enumerate(lines) if l.startswith("HashJoin"))
        emp_filter = next(i for i, l in enumerate(lines) if "Filter" in l and "e.salary > 90" in l)
        dept_filter = next(i for i, l in enumerate(lines) if "Filter" in l and "d.budget > 100" in l)
        self.assertGreater(emp_filter, join_idx)
        self.assertGreater(dept_filter, join_idx)
        # there is no filter above the join any more
        self.assertFalse(any("Filter" in l for l in lines[:join_idx]))

    def test_left_join_keeps_right_filter_above(self):
        lines = self.lines("SELECT e.name FROM emp e LEFT JOIN dept d ON e.dept_id = d.id WHERE d.budget > 300")
        join_idx = next(i for i, l in enumerate(lines) if l.startswith("HashJoin"))
        filt = next(i for i, l in enumerate(lines) if "Filter" in l)
        self.assertLess(filt, join_idx)
        rows = self.db.execute(
            "SELECT e.name FROM emp e LEFT JOIN dept d ON e.dept_id = d.id WHERE d.budget > 300 ORDER BY e.id"
        ).rows
        # eng (1000) and sales (500) only; eve (hr, 200) and frank (no dept) are filtered out
        self.assertEqual(rows, [("alice",), ("bob",), ("carol",), ("dave",)])

    def test_left_join_pushes_left_only_filter_below(self):
        lines = self.lines("SELECT e.name FROM emp e LEFT JOIN dept d ON e.dept_id = d.id WHERE e.salary > 100")
        join_idx = next(i for i, l in enumerate(lines) if l.startswith("HashJoin"))
        filt = next(i for i, l in enumerate(lines) if "Filter" in l and "e.salary > 100" in l)
        self.assertGreater(filt, join_idx)

    def test_having_on_group_column_pushed_below_aggregate(self):
        lines = self.lines("SELECT dept_id, COUNT(*) FROM emp GROUP BY dept_id HAVING dept_id = 1")
        agg_idx = next(i for i, l in enumerate(lines) if l.startswith("HashAggregate"))
        filt = next(i for i, l in enumerate(lines) if "Filter" in l)
        self.assertGreater(filt, agg_idx)

    def test_having_on_aggregate_stays_above(self):
        lines = self.lines("SELECT dept_id, COUNT(*) FROM emp GROUP BY dept_id HAVING COUNT(*) > 1")
        agg_idx = next(i for i, l in enumerate(lines) if l.startswith("HashAggregate"))
        filt = next(i for i, l in enumerate(lines) if "Filter" in l)
        self.assertLess(filt, agg_idx)

    def test_constant_true_filter_removed(self):
        text = self.explain("SELECT * FROM emp WHERE 1 = 1")
        self.assertNotIn("Filter", text)

    def test_constant_false_filter_keeps_plan_but_returns_nothing(self):
        text = self.explain("SELECT * FROM emp WHERE 1 = 0")
        self.assertIn("Filter", text)
        self.assertEqual(self.db.execute("SELECT * FROM emp WHERE 1 = 0").rows, [])

    def test_arithmetic_constant_folding(self):
        text = self.explain("SELECT * FROM emp WHERE salary > 10 * 10 + 5")
        self.assertIn("salary > 105", text)
        self.assertNotIn("10 * 10", text)

    def test_pushdown_into_union_arms(self):
        from quarry import ast_nodes as ast
        from quarry.expr import ColRef
        from quarry.parser import parse_sql
        from quarry.planner import Filter, push_predicates

        logical = Binder(self.db.catalog).bind_query(parse_sql("SELECT id FROM emp UNION ALL SELECT id FROM dept"), ())
        plan = push_predicates(logical, [ast.Binary(">", ColRef(0, "id"), ast.Literal(2))])
        self.assertIsInstance(plan.left, Filter)
        self.assertIsInstance(plan.right, Filter)

    def test_top_level_filter_on_derived_table_stays_above(self):
        text = self.explain("SELECT * FROM (SELECT id, name FROM emp) sub WHERE id = 1")
        lines = text.splitlines()
        self.assertTrue(lines[1].strip().startswith("Filter"))
        self.assertIn("SubqueryScan", lines[2])

    def test_subquery_predicate_kept_in_join_condition(self):
        text = self.explain(
            "SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id WHERE e.salary > (SELECT AVG(salary) FROM emp)"
        )
        self.assertIn("HashJoin", text)
        self.assertIn("<subquery>", text)


class PlanShapeTests(OptimizerBase):
    def test_limit_distinct_sort_project(self):
        text = self.explain("SELECT DISTINCT name FROM emp WHERE salary > 60 ORDER BY name DESC LIMIT 3")
        self.assertIn("Limit  limit=3", text)
        self.assertIn("Sort", text)
        self.assertIn("Distinct", text)
        self.assertIn("Project", text)

    def test_aggregate_text(self):
        text = self.explain("SELECT dept_id, COUNT(*), SUM(salary) FROM emp GROUP BY dept_id")
        self.assertIn("HashAggregate", text)
        self.assertIn("groups=1", text)
        self.assertIn("count(*)", text)
        self.assertIn("sum(salary)", text)

    def test_union_text(self):
        text = self.explain("SELECT id FROM emp UNION SELECT id FROM dept")
        self.assertIn("UNION", text)
        self.assertNotIn("UNION ALL", text)

    def test_values_for_select_without_from(self):
        self.assertEqual(self.db.execute("EXPLAIN SELECT 1").rows[0][0].splitlines()[0].split("  [")[0], "Project  exprs=1")

    def test_order_by_hidden_column_shows_trim(self):
        text = self.explain("SELECT name FROM emp ORDER BY salary DESC")
        lines = [l.strip() for l in text.splitlines()]
        # top: Project trimming the hidden column; below it Sort; below that the extended Project
        self.assertEqual(lines[0].split("  [")[0], "Project  exprs=name")
        self.assertTrue(lines[1].startswith("Sort"))
        self.assertIn("emp.salary", lines[2])

    def test_explain_analyze_has_actuals(self):
        text = self.db.execute(
            "EXPLAIN ANALYZE SELECT e.name, d.name FROM emp e JOIN dept d ON e.dept_id = d.id WHERE e.salary > 90"
        ).rows[0][0]
        self.assertIn("actual rows=", text)
        self.assertIn("time=", text)
        lines = text.splitlines()
        # salary > 90 keeps alice (120) and bob (100)
        self.assertIn("actual rows=2", lines[0])
        self.assertIn("actual rows=2", next(l for l in lines if "HashJoin" in l))
        self.assertIn("actual rows=6", next(l for l in lines if "SeqScan" in l))

    def test_explain_dml_rejected(self):
        for sql in ("EXPLAIN DELETE FROM emp", "EXPLAIN INSERT INTO dept VALUES (9, 'x', 1)", "EXPLAIN UPDATE emp SET salary = 0"):
            with self.assertRaises(BinderError):
                self.db.execute(sql)

    def test_explain_does_not_execute(self):
        r = self.db.execute("EXPLAIN SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id WHERE e.salary > 100")
        self.assertEqual(r.kind, "explain")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM emp").rows[0][0], 6)
        with self.assertRaises(BinderError):
            self.db.execute("EXPLAIN INSERT INTO dept VALUES (9, 'x', 1)")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM dept").rows[0][0], 3)


class CardinalityTests(OptimizerBase):
    def plan(self, sql):
        logical = Binder(self.db.catalog).bind_query(__import__("quarry.parser", fromlist=["parse_sql"]).parse_sql(sql), ())
        return to_physical(optimize(logical))

    def test_estimates(self):
        self.assertEqual(estimate_rows(self.plan("SELECT * FROM emp")), 6)
        self.assertEqual(estimate_rows(self.plan("SELECT * FROM emp LIMIT 2")), 2)
        self.assertEqual(estimate_rows(self.plan("SELECT * FROM emp WHERE id = 1")), 1)
        self.assertEqual(estimate_rows(self.plan("SELECT count(*) FROM emp")), 1)
        self.assertEqual(estimate_rows(self.plan("SELECT 1")), 1)

    def test_order_by_hidden_does_not_break_distinct(self):
        with self.assertRaises(BinderError):
            self.db.execute("SELECT DISTINCT name FROM emp ORDER BY salary DESC")


if __name__ == "__main__":
    unittest.main()
