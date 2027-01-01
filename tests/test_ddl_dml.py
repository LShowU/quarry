import unittest

from quarry.database import Database
from quarry.errors import BinderError, ConstraintError, ExecutionError, QuarryError, TypeMismatch


class BaseDB(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")

    def tearDown(self):
        self.db.close()

    def q(self, sql):
        return self.db.execute(sql).rows

    def one(self, sql):
        rows = self.q(sql)
        return rows[0][0] if rows else None


class DDLTests(BaseDB):
    def test_create_table_and_schema(self):
        r = self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, name TEXT NOT NULL, score REAL DEFAULT 0.5)")
        self.assertEqual(r.kind, "ddl")
        self.assertEqual(self.db.tables(), ["t"])
        schema = self.db.schema()["t"]
        self.assertEqual(len(schema), 3)
        self.assertIn("PRIMARY KEY", schema[0])
        self.assertIn("NOT NULL", schema[1])
        self.assertIn("DEFAULT 0.5", schema[2])

    def test_create_table_duplicate(self):
        self.db.execute("CREATE TABLE t (id INT)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE TABLE t (id INT)")
        r = self.db.execute("CREATE TABLE IF NOT EXISTS t (id INT)")
        self.assertIn("already exists", r.message)

    def test_create_table_errors(self):
        with self.assertRaises(BinderError):
            self.db.execute("CREATE TABLE t (a BLOB)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE TABLE t (a INT, a TEXT)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE TABLE t (a INT PRIMARY KEY, b INT PRIMARY KEY)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE TABLE t (a TEXT PRIMARY KEY)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE TABLE t (a TEXT UNIQUE)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE TABLE t (a INT DEFAULT b)")

    def test_type_aliases_in_ddl(self):
        self.db.execute("CREATE TABLE t (a INTEGER, b VARCHAR, c DOUBLE, d BOOLEAN)")
        self.assertEqual([c.type for c in self.db.catalog.table("t").columns], ["INT", "TEXT", "REAL", "BOOL"])

    def test_drop_table(self):
        self.db.execute("CREATE TABLE t (id INT)")
        self.db.execute("DROP TABLE t")
        self.assertEqual(self.db.tables(), [])
        with self.assertRaises(BinderError):
            self.db.execute("DROP TABLE t")
        r = self.db.execute("DROP TABLE IF EXISTS t")
        self.assertIn("does not exist", r.message)

    def test_drop_table_removes_indexes(self):
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY)")
        self.assertIn("t_pk", self.db.catalog.index_names())
        self.db.execute("DROP TABLE t")
        self.assertEqual(self.db.catalog.index_names(), [])

    def test_create_index(self):
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, n INT, label TEXT)")
        self.db.execute("INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b')")
        r = self.db.execute("CREATE UNIQUE INDEX idx_n ON t (n)")
        self.assertEqual(r.kind, "ddl")
        self.assertIsNotNone(self.db.catalog.table("t").index_for("n"))
        self.assertEqual(self.one("SELECT label FROM t WHERE n = 20"), "b")

    def test_create_index_errors(self):
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, n INT, label TEXT)")
        self.db.execute("INSERT INTO t VALUES (1, 10, 'a')")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE INDEX i1 ON t (nope)")
        # non-INT columns are indexable (byte-key indexes)
        self.db.execute("CREATE INDEX i2 ON t (label)")
        self.assertIsNotNone(self.db.catalog.table("t").index_for("label"))
        self.db.execute("CREATE INDEX i3 ON t (n)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE INDEX i4 ON t (n)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE INDEX i3 ON t (id)")
        self.db.execute("CREATE TABLE u (a INT, b INT)")
        self.db.execute("INSERT INTO u VALUES (1, 1), (1, 2)")
        with self.assertRaises(ConstraintError):
            self.db.execute("CREATE UNIQUE INDEX u_a ON u (a)")
        # failed index leaves no partial schema behind
        self.assertIsNone(self.db.catalog.table("u").index_for("a"))


class InsertTests(BaseDB):
    def setUp(self):
        super().setUp()
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, name TEXT NOT NULL, score INT DEFAULT 7)")

    def test_basic_insert(self):
        r = self.db.execute("INSERT INTO t VALUES (1, 'a', 10), (2, 'b', 20)")
        self.assertEqual((r.kind, r.rowcount), ("dml", 2))
        self.assertEqual(self.q("SELECT id, name, score FROM t ORDER BY id"), [(1, "a", 10), (2, "b", 20)])

    def test_column_subset_applies_defaults_and_nulls(self):
        self.db.execute("CREATE TABLE u (id INT PRIMARY KEY, name TEXT, score INT DEFAULT 7)")
        self.db.execute("INSERT INTO u (id, name) VALUES (1, 'a')")
        self.assertEqual(self.q("SELECT id, name, score FROM u"), [(1, "a", 7)])
        self.db.execute("INSERT INTO u (id) VALUES (2)")
        self.assertEqual(self.q("SELECT id, name, score FROM u WHERE id = 2"), [(2, None, 7)])

    def test_not_null_violation(self):
        with self.assertRaises(ConstraintError) as ctx:
            self.db.execute("INSERT INTO t (id) VALUES (1)")
        self.assertIn("NOT NULL", str(ctx.exception))
        self.assertEqual(self.q("SELECT * FROM t"), [])

    def test_null_explicit_into_defaulted_column(self):
        self.db.execute("CREATE TABLE u (id INT, v INT DEFAULT 5)")
        self.db.execute("INSERT INTO u VALUES (1, NULL)")
        self.assertEqual(self.q("SELECT v FROM u"), [(None,)])

    def test_primary_key_violation(self):
        self.db.execute("INSERT INTO t VALUES (1, 'a', 1)")
        with self.assertRaises(ConstraintError):
            self.db.execute("INSERT INTO t VALUES (1, 'b', 2)")
        self.assertEqual(self.q("SELECT COUNT(*) FROM t"), [(1,)])

    def test_unique_violation(self):
        self.db.execute("CREATE TABLE u (id INT, n INT UNIQUE)")
        self.db.execute("INSERT INTO u VALUES (1, 5)")
        with self.assertRaises(ConstraintError):
            self.db.execute("INSERT INTO u VALUES (2, 5)")
        self.db.execute("INSERT INTO u VALUES (3, NULL)")
        self.db.execute("INSERT INTO u VALUES (4, NULL)")  # NULLs are not considered equal
        self.assertEqual(self.q("SELECT COUNT(*) FROM u"), [(3,)])

    def test_multi_row_statement_is_atomic(self):
        with self.assertRaises(ConstraintError):
            self.db.execute("INSERT INTO t VALUES (1, 'a', 1), (2, 'b', 2), (1, 'dup', 3)")
        self.assertEqual(self.q("SELECT COUNT(*) FROM t"), [(0,)])

    def test_type_errors(self):
        with self.assertRaises(TypeMismatch):
            self.db.execute("INSERT INTO t VALUES (1, 'a', 'not an int')")
        with self.assertRaises(TypeMismatch):
            self.db.execute("INSERT INTO t VALUES (1.5, 'a', 1)")
        with self.assertRaises(TypeMismatch):
            self.db.execute("INSERT INTO t VALUES (1, 42, 1)")

    def test_value_count_and_column_errors(self):
        with self.assertRaises(BinderError):
            self.db.execute("INSERT INTO t VALUES (1, 'a')")
        with self.assertRaises(BinderError):
            self.db.execute("INSERT INTO t (id, nope) VALUES (1, 2)")
        with self.assertRaises(BinderError):
            self.db.execute("INSERT INTO t (id, id) VALUES (1, 2)")
        with self.assertRaises(BinderError):
            self.db.execute("INSERT INTO t VALUES (1, 'a', id + 1)")
        with self.assertRaises(BinderError):
            self.db.execute("INSERT INTO nope VALUES (1)")

    def test_bool_and_real_coercion(self):
        self.db.execute("CREATE TABLE f (b BOOL, r REAL)")
        self.db.execute("INSERT INTO f VALUES (1, 3), (0, 2.5)")
        rows = self.q("SELECT b, r FROM f ORDER BY r")
        self.assertEqual(rows, [(False, 2.5), (True, 3.0)])
        self.assertIsInstance(rows[1][1], float)

    def test_insert_many_rows_spans_pages(self):
        self.db.execute("CREATE TABLE big (id INT PRIMARY KEY, payload TEXT)")
        values = ", ".join(f"({i}, '{'x' * 200}')" for i in range(300))
        r = self.db.execute(f"INSERT INTO big VALUES {values}")
        self.assertEqual(r.rowcount, 300)
        self.assertEqual(self.one("SELECT COUNT(*) FROM big"), 300)
        self.assertEqual(self.one("SELECT MIN(id) FROM big"), 0)
        self.assertEqual(self.one("SELECT MAX(id) FROM big"), 299)


class InsertSelectTests(BaseDB):
    def setUp(self):
        super().setUp()
        self.db.execute("CREATE TABLE src (id INT PRIMARY KEY, name TEXT, dept INT)")
        self.db.execute("INSERT INTO src VALUES (1, 'alice', 1), (2, 'bob', 1), (3, 'carol', 2)")
        self.db.execute("CREATE TABLE dst (id INT PRIMARY KEY, name TEXT, score INT DEFAULT 7)")

    def test_insert_select_with_column_list(self):
        r = self.db.execute("INSERT INTO dst (id, name) SELECT id, name FROM src WHERE dept = 1")
        self.assertEqual((r.kind, r.rowcount), ("dml", 2))
        self.assertEqual(self.q("SELECT id, name, score FROM dst ORDER BY id"), [(1, "alice", 7), (2, "bob", 7)])

    def test_insert_select_without_column_list(self):
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, name TEXT, score INT)")
        r = self.db.execute("INSERT INTO t SELECT id, name, dept FROM src ORDER BY id")
        self.assertEqual(r.rowcount, 3)
        self.assertEqual(self.q("SELECT * FROM t ORDER BY id"), [(1, "alice", 1), (2, "bob", 1), (3, "carol", 2)])

    def test_insert_select_with_expressions_and_order_limit(self):
        r = self.db.execute(
            "INSERT INTO dst (id, name) SELECT id + 10, UPPER(name) FROM src ORDER BY id DESC LIMIT 2"
        )
        self.assertEqual(r.rowcount, 2)
        self.assertEqual(self.q("SELECT id, name FROM dst ORDER BY id"), [(12, "BOB"), (13, "CAROL")])

    def test_insert_select_empty_result(self):
        r = self.db.execute("INSERT INTO dst (id, name) SELECT id, name FROM src WHERE id > 100")
        self.assertEqual(r.rowcount, 0)
        self.assertEqual(self.q("SELECT COUNT(*) FROM dst"), [(0,)])

    def test_insert_select_from_the_same_table(self):
        # the source is materialised first, so the scan does not see its own inserts
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, n INT)")
        self.db.execute("INSERT INTO t VALUES (1, 10)")
        r = self.db.execute("INSERT INTO t SELECT id + 10, n + 1 FROM t")
        self.assertEqual(r.rowcount, 1)
        self.assertEqual(self.q("SELECT id, n FROM t ORDER BY id"), [(1, 10), (11, 11)])

    def test_insert_select_column_count_mismatch(self):
        with self.assertRaises(BinderError) as ctx:
            self.db.execute("INSERT INTO dst (id, name) SELECT id, name, dept FROM src")
        self.assertIn("INSERT has 3 value(s) for 2 target column(s)", str(ctx.exception))
        with self.assertRaises(BinderError) as ctx:
            self.db.execute("INSERT INTO dst SELECT id, name FROM src")
        self.assertIn("INSERT has 2 value(s) for 3 target column(s)", str(ctx.exception))
        self.assertEqual(self.q("SELECT COUNT(*) FROM dst"), [(0,)])

    def test_insert_select_type_error_rolls_back(self):
        with self.assertRaises(TypeMismatch) as ctx:
            self.db.execute("INSERT INTO dst (id, name) SELECT id, dept FROM src")
        self.assertIn("expected TEXT for column 'dst.name'", str(ctx.exception))
        self.assertEqual(self.q("SELECT COUNT(*) FROM dst"), [(0,)])

    def test_insert_select_constraint_conflict_is_atomic(self):
        self.db.execute("INSERT INTO dst VALUES (1, 'alice', 1)")
        with self.assertRaises(ConstraintError):
            self.db.execute("INSERT INTO dst (id, name) SELECT id, name FROM src ORDER BY id")
        self.assertEqual(self.q("SELECT id FROM dst"), [(1,)])

    def test_insert_select_unknown_column_and_table(self):
        with self.assertRaises(BinderError):
            self.db.execute("INSERT INTO dst (id, nope) SELECT id, name FROM src")
        with self.assertRaises(BinderError):
            self.db.execute("INSERT INTO dst (id, name) SELECT id, name FROM nope")
        with self.assertRaises(BinderError):
            self.db.execute("INSERT INTO nope SELECT id, name FROM src")


class UpdateDeleteTests(BaseDB):
    def setUp(self):
        super().setUp()
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, name TEXT, score INT UNIQUE)")
        self.db.execute("INSERT INTO t VALUES (1, 'a', 10), (2, 'b', 20), (3, 'c', 30)")

    def test_update_expression_on_old_values(self):
        r = self.db.execute("UPDATE t SET score = score + 5, name = UPPER(name) WHERE id >= 2")
        self.assertEqual(r.rowcount, 2)
        self.assertEqual(self.q("SELECT id, name, score FROM t ORDER BY id"), [(1, "a", 10), (2, "B", 25), (3, "C", 35)])

    def test_update_all_rows(self):
        # score is UNIQUE: collapsing every row to 0 hits a conflict and the whole statement rolls back
        with self.assertRaises(ConstraintError):
            self.db.execute("UPDATE t SET score = 0")
        self.assertEqual(self.q("SELECT score FROM t ORDER BY id"), [(10,), (20,), (30,)])
        # without a unique column, updating all rows works
        self.db.execute("UPDATE t SET name = 'all'")
        self.assertEqual(self.q("SELECT DISTINCT name FROM t"), [("all",)])

    def test_update_primary_key_moves_index(self):
        self.db.execute("UPDATE t SET id = 100 WHERE id = 1")
        self.assertEqual(self.q("SELECT id, score FROM t WHERE id = 100"), [(100, 10)])
        self.assertEqual(self.q("SELECT id FROM t WHERE id = 1"), [])
        self.assertEqual(self.one("SELECT COUNT(*) FROM t"), 3)

    def test_update_unique_conflict_rolls_back(self):
        with self.assertRaises(ConstraintError):
            self.db.execute("UPDATE t SET score = 20 WHERE id = 1")
        self.assertEqual(self.q("SELECT id, score FROM t ORDER BY id"), [(1, 10), (2, 20), (3, 30)])

    def test_update_not_null_conflict(self):
        self.db.execute("CREATE TABLE u (id INT, v TEXT NOT NULL)")
        self.db.execute("INSERT INTO u VALUES (1, 'x')")
        with self.assertRaises(ConstraintError):
            self.db.execute("UPDATE u SET v = NULL")
        self.assertEqual(self.q("SELECT v FROM u"), [("x",)])

    def test_update_with_subquery(self):
        self.db.execute("UPDATE t SET score = score + 100 WHERE id IN (SELECT id FROM t WHERE score > 15)")
        self.assertEqual(self.q("SELECT score FROM t ORDER BY id"), [(10,), (120,), (130,)])

    def test_delete_where_and_all(self):
        r = self.db.execute("DELETE FROM t WHERE score >= 20")
        self.assertEqual(r.rowcount, 2)
        self.assertEqual(self.q("SELECT id FROM t"), [(1,)])
        self.assertEqual(self.one("SELECT score FROM t WHERE id = 1"), 10)
        r = self.db.execute("DELETE FROM t")
        self.assertEqual(r.rowcount, 1)
        self.assertEqual(self.q("SELECT COUNT(*) FROM t"), [(0,)])
        self.assertEqual(self.q("SELECT * FROM t"), [])

    def test_delete_then_reinsert_same_key(self):
        self.db.execute("DELETE FROM t WHERE id = 2")
        self.db.execute("INSERT INTO t VALUES (2, 'new', 20)")
        self.assertEqual(self.q("SELECT name FROM t WHERE id = 2"), [("new",)])
        self.assertEqual(self.q("SELECT name FROM t WHERE score = 20"), [("new",)])

    def test_unknown_columns(self):
        with self.assertRaises(BinderError):
            self.db.execute("UPDATE t SET nope = 1")
        with self.assertRaises(BinderError):
            self.db.execute("UPDATE nope SET x = 1")
        with self.assertRaises(BinderError):
            self.db.execute("DELETE FROM nope")


if __name__ == "__main__":
    unittest.main()
