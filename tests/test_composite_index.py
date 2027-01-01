import json
import os
import tempfile
import unittest

from quarry.database import Database
from quarry.errors import BinderError, ConstraintError, StorageError
from quarry.parser import parse_sql
from quarry.storage.keytree import KeyTree
from quarry.storage.pager import PAGE_SIZE, Pager, read_catalog_page, write_catalog_page
from quarry.storage.txn import Transaction
from quarry.values import encode_key, encode_key_value


class CompositeIndexBase(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, a INT, b TEXT, c REAL, d BOOL)")
        self.db.execute(
            "INSERT INTO t VALUES "
            "(1, 1, 'x', 1.5, true), (2, 1, 'y', 2.5, false), "
            "(3, 2, 'x', 1.5, true), (4, 1, NULL, 3.0, true)"
        )

    def tearDown(self):
        self.db.close()

    def explain(self, sql):
        return self.db.execute("EXPLAIN " + sql).rows[0][0]

    def q(self, sql):
        return self.db.execute(sql).rows


class CreateCompositeIndexTests(CompositeIndexBase):
    def test_parser_accepts_column_list(self):
        stmt = parse_sql("CREATE UNIQUE INDEX idx ON t (a, b, c)")
        self.assertEqual(stmt.columns, ["a", "b", "c"])
        self.assertEqual(stmt.column, "a")  # compatibility helper
        self.assertTrue(stmt.unique)

    def test_create_composite_index_multi_type_columns(self):
        self.db.execute("CREATE INDEX idx_abc ON t (a, b, c)")
        idx = self.db.catalog.table("t").index_for("a")
        self.assertEqual(idx.name, "idx_abc")
        self.assertEqual(idx.columns, ["a", "b", "c"])
        self.assertEqual(idx.kind, "bytes")
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 AND b = 'x' AND c = 1.5"), [(1,)])

    def test_create_composite_index_errors(self):
        with self.assertRaises(BinderError):
            self.db.execute("CREATE INDEX bad1 ON t (a, nope)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE INDEX bad2 ON t (a, a)")
        self.db.execute("CREATE INDEX ok ON t (a, b)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE INDEX dup_leading ON t (a, c)")
        with self.assertRaises(BinderError):
            self.db.execute("CREATE INDEX ok ON t (c, d)")

    def test_unique_composite_index_creation_rejects_existing_duplicates(self):
        self.db.execute("INSERT INTO t VALUES (5, 1, 'x', 4.5, false)")
        with self.assertRaises(ConstraintError):
            self.db.execute("CREATE UNIQUE INDEX u_ab ON t (a, b)")
        self.assertIsNone(self.db.catalog.table("t").index_for("a"))


class CompositePlannerTests(CompositeIndexBase):
    def setUp(self):
        super().setUp()
        self.db.execute("CREATE INDEX idx_ab ON t (a, b)")

    def test_prefix_equality_uses_index(self):
        plan = self.explain("SELECT id FROM t WHERE a = 1")
        self.assertIn("IndexScan", plan)
        self.assertIn("index=idx_ab", plan)
        self.assertIn("columns=(a, b)", plan)
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 ORDER BY id"), [(1,), (2,), (4,)])

    def test_full_equality_uses_index(self):
        plan = self.explain("SELECT id FROM t WHERE a = 1 AND b = 'x'")
        self.assertIn("IndexScan", plan)
        self.assertIn("index=idx_ab", plan)
        self.assertNotIn("SeqScan", plan)
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 AND b = 'x'"), [(1,)])

    def test_leading_range_uses_index(self):
        plan = self.explain("SELECT id FROM t WHERE a > 1")
        self.assertIn("IndexScan", plan)
        self.assertIn("index=idx_ab", plan)
        self.assertEqual(self.q("SELECT id FROM t WHERE a > 1"), [(3,)])

    def test_second_column_alone_is_not_indexed(self):
        plan = self.explain("SELECT id FROM t WHERE b = 'x'")
        self.assertNotIn("IndexScan", plan)
        self.assertIn("SeqScan", plan)
        self.assertEqual(self.q("SELECT id FROM t WHERE b = 'x' ORDER BY id"), [(1,), (3,)])

    def test_range_on_second_column_uses_index_with_residual_filter(self):
        plan = self.explain("SELECT id FROM t WHERE a = 1 AND b > 'm'")
        self.assertIn("IndexScan", plan)
        self.assertIn("Filter", plan)
        self.assertIn("b > 'm'", plan)
        # the NULL b row must be filtered out by the residual predicate
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 AND b > 'm' ORDER BY id"), [(1,), (2,)])

    def test_mixed_type_real_bool_composite_index(self):
        self.db.execute("CREATE INDEX idx_cd ON t (c, d)")
        plan = self.explain("SELECT id FROM t WHERE c = 1.5 AND d = true")
        self.assertIn("IndexScan", plan)
        self.assertIn("index=idx_cd", plan)
        self.assertEqual(self.q("SELECT id FROM t WHERE c = 1.5 AND d = true ORDER BY id"), [(1,), (3,)])
        self.assertEqual(self.q("SELECT id FROM t WHERE c > 0.5 ORDER BY id"), [(1,), (2,), (3,), (4,)])

    def test_explain_analyze_runs_composite_index_scan(self):
        plan = self.db.execute(
            "EXPLAIN ANALYZE SELECT id FROM t WHERE a = 1 AND b = 'y'"
        ).rows[0][0]
        self.assertIn("IndexScan", plan)
        self.assertIn("actual rows=1", plan)


class CompositeIndexMaintenanceTests(CompositeIndexBase):
    def test_unique_composite_enforced_on_all_columns(self):
        self.db.execute("CREATE UNIQUE INDEX u_ab ON t (a, b)")
        with self.assertRaises(ConstraintError):
            self.db.execute("INSERT INTO t VALUES (10, 1, 'x', 9.0, false)")
        self.db.execute("INSERT INTO t VALUES (10, 1, 'z', 9.0, false)")
        self.db.execute("INSERT INTO t VALUES (11, 2, 'z', 9.0, false)")
        self.assertEqual(self.q("SELECT COUNT(*) FROM t"), [(6,)])

    def test_unique_composite_allows_duplicate_null_components(self):
        self.db.execute("CREATE UNIQUE INDEX u_ab ON t (a, b)")
        self.db.execute("INSERT INTO t VALUES (10, 1, NULL, 9.0, false)")
        self.db.execute("INSERT INTO t VALUES (11, NULL, NULL, 9.0, false)")
        self.db.execute("INSERT INTO t VALUES (12, NULL, NULL, 9.0, false)")
        self.assertEqual(self.q("SELECT COUNT(*) FROM t"), [(7,)])

    def test_prefix_scan_keeps_rows_with_null_in_later_column(self):
        self.db.execute("CREATE INDEX idx_ab ON t (a, b)")
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 ORDER BY id"), [(1,), (2,), (4,)])

    def test_update_maintains_composite_index(self):
        self.db.execute("CREATE INDEX idx_ab ON t (a, b)")
        self.db.execute("UPDATE t SET b = 'q' WHERE id = 1")
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 AND b = 'x'"), [])
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 AND b = 'q'"), [(1,)])
        plan = self.explain("SELECT id FROM t WHERE a = 1 AND b = 'q'")
        self.assertIn("IndexScan", plan)

    def test_update_unique_composite_conflict_rolls_back(self):
        self.db.execute("CREATE UNIQUE INDEX u_ab ON t (a, b)")
        with self.assertRaises(ConstraintError):
            self.db.execute("UPDATE t SET a = 1, b = 'x' WHERE id = 2")
        self.assertEqual(self.q("SELECT id, a, b FROM t ORDER BY id")[1], (2, 1, "y"))
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 AND b = 'y'"), [(2,)])

    def test_delete_removes_composite_index_entries(self):
        self.db.execute("CREATE UNIQUE INDEX u_ab ON t (a, b)")
        self.db.execute("DELETE FROM t WHERE id = 1")
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 AND b = 'x'"), [])
        self.assertEqual(self.q("SELECT id FROM t WHERE a = 1 ORDER BY id"), [(2,), (4,)])
        self.db.execute("INSERT INTO t VALUES (10, 1, 'x', 9.0, false)")

    def test_composite_index_persists_across_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "composite.db")
            db = Database(path)
            db.executescript(
                """
                CREATE TABLE u (id INT PRIMARY KEY, a INT, b TEXT);
                INSERT INTO u VALUES (1, 1, 'x'), (2, 1, 'y'), (3, 2, 'x');
                CREATE UNIQUE INDEX u_ab ON u (a, b);
                """
            )
            db.close()
            again = Database(path)
            try:
                plan = again.execute("EXPLAIN SELECT id FROM u WHERE a = 1 AND b = 'y'").rows[0][0]
                self.assertIn("IndexScan", plan)
                self.assertIn("index=u_ab", plan)
                self.assertEqual(again.execute("SELECT id FROM u WHERE a = 1 ORDER BY id").rows, [(1,), (2,)])
                self.assertEqual(again.execute("SELECT id FROM u WHERE a = 1 AND b = 'y'").rows, [(2,)])
            finally:
                again.close()

    def test_old_single_column_catalog_still_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "old.db")
            db = Database(path)
            db.executescript(
                """
                CREATE TABLE users (id INT PRIMARY KEY, name TEXT NOT NULL, score INT);
                CREATE INDEX idx_score ON users (score);
                INSERT INTO users VALUES (1, 'alice', 10), (2, 'bob', 20), (3, 'carol', 30);
                """
            )
            db.close()
            pager = Pager(path)
            data = json.loads(read_catalog_page(pager).decode("utf-8"))
            for table in data["tables"].values():
                for idx in table["indexes"].values():
                    idx["column"] = idx.pop("columns")[0]
                    idx.pop("kind", None)
            write_catalog_page(pager, json.dumps(data, separators=(",", ":")).encode("utf-8"))
            pager.close()
            again = Database(path)
            try:
                idx = again.catalog.table("users").index_for("score")
                self.assertIsNotNone(idx)
                self.assertEqual(idx.columns, ["score"])
                self.assertEqual(idx.kind, "int")
                plan = again.execute("EXPLAIN SELECT name FROM users WHERE score = 20").rows[0][0]
                self.assertIn("IndexScan", plan)
                self.assertIn("index=idx_score", plan)
                self.assertEqual(again.execute("SELECT name FROM users WHERE score = 20").rows, [("bob",)])
            finally:
                again.close()


class KeyTreeTests(unittest.TestCase):
    def setUp(self):
        self.pager = Pager(None)
        self.txn = Transaction(self.pager)
        self.tree = KeyTree.create(self.txn)

    def test_mixed_type_value_encoding_order(self):
        values = [
            (None, "INT"),
            (-5, "INT"),
            (0, "INT"),
            (5, "INT"),
            (-1.5, "REAL"),
            (0.0, "REAL"),
            (2.5, "REAL"),
            ("a", "TEXT"),
            ("ab", "TEXT"),
            ("b", "TEXT"),
            (False, "BOOL"),
            (True, "BOOL"),
        ]
        encoded = sorted(((encode_key_value(v, typ), v) for v, typ in values), key=lambda item: item[0])
        self.assertEqual(
            [v for _key, v in encoded],
            [None, -5, 0, 5, -1.5, 0.0, 2.5, "a", "ab", "b", False, True],
        )

    def test_composite_keys_order_and_prefix_range(self):
        rows = [(2, "b"), (1, "z"), (1, "a"), (2, "a"), (1, "m")]
        for rid, (a, b) in enumerate(rows):
            self.tree.insert(encode_key([a, b], ["INT", "TEXT"]), rid)
        keys = [key for key, _rid in self.tree.scan_all()]
        self.assertEqual(keys, sorted(encode_key([a, b], ["INT", "TEXT"]) for a, b in rows))
        prefix = encode_key([1], ["INT"])
        successor = bytearray(prefix)
        while successor and successor[-1] == 0xFF:
            successor.pop()
        successor[-1] += 1
        found = list(self.tree.iter_range(prefix, bytes(successor), True, False))
        self.assertEqual(len(found), 3)
        self.assertEqual([key for key, _rid in found], sorted(key for key, _rid in found))

    def test_variable_keys_split_delete_and_reopen(self):
        def key_for(i):
            return encode_key([i % 37, "k" * (i % 50)], ["INT", "TEXT"])

        for i in range(600):
            self.tree.insert(key_for(i), i)
        self.txn.commit()
        txn2 = Transaction(self.pager)
        tree2 = KeyTree(txn2, self.tree.root_page)
        self.assertEqual(len(list(tree2.scan_all())), 600)
        for i in range(0, 600, 5):
            self.assertTrue(tree2.delete(key_for(i), i))
        remaining = list(tree2.scan_all())
        self.assertEqual(len(remaining), 480)
        self.assertEqual([key for key, _rid in remaining], sorted(key for key, _rid in remaining))
        self.assertTrue(tree2.has_key(key_for(1)))
        self.assertFalse(tree2.has_key(key_for(0)))

    def test_oversized_key_is_rejected(self):
        with self.assertRaises(StorageError):
            self.tree.insert(b"x" * PAGE_SIZE, 1)


if __name__ == "__main__":
    unittest.main()
