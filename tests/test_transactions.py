import tempfile
import unittest
from pathlib import Path

from quarry.database import Database
from quarry.errors import BinderError, ConstraintError, TransactionError
from quarry.storage.pager import Pager
from quarry.storage.txn import Transaction
from quarry.storage.wal import wal_path_for


class TransactionStateTests(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.db.execute("CREATE TABLE t (id INT PRIMARY KEY, name TEXT)")
        self.db.execute("INSERT INTO t VALUES (1, 'one')")

    def tearDown(self):
        self.db.close()

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM t").rows[0][0]

    def test_begin_commit_rollback(self):
        self.assertFalse(self.db.in_transaction)
        self.db.execute("BEGIN")
        self.assertTrue(self.db.in_transaction)
        self.db.execute("INSERT INTO t VALUES (2, 'two')")
        self.assertEqual(self.count(), 2)  # visible inside the transaction
        self.db.execute("ROLLBACK")
        self.assertFalse(self.db.in_transaction)
        self.assertEqual(self.count(), 1)

        self.db.execute("BEGIN")
        self.db.execute("INSERT INTO t VALUES (3, 'three')")
        self.db.execute("COMMIT")
        self.assertEqual(self.count(), 2)

    def test_transaction_control_errors(self):
        with self.assertRaises(TransactionError):
            self.db.execute("COMMIT")
        with self.assertRaises(TransactionError):
            self.db.execute("ROLLBACK")
        self.db.execute("BEGIN")
        with self.assertRaises(TransactionError):
            self.db.execute("BEGIN")
        self.db.execute("COMMIT")

    def test_ddl_is_transactional(self):
        self.db.execute("BEGIN")
        self.db.execute("CREATE TABLE u (id INT)")
        self.db.execute("INSERT INTO u VALUES (1)")
        self.assertIn("u", self.db.tables())
        self.db.execute("ROLLBACK")
        self.assertNotIn("u", self.db.tables())
        with self.assertRaises(BinderError):
            self.db.execute("SELECT * FROM u")

        self.db.execute("BEGIN")
        self.db.execute("DROP TABLE t")
        self.assertNotIn("t", self.db.tables())
        self.db.execute("ROLLBACK")
        self.assertIn("t", self.db.tables())
        self.assertEqual(self.count(), 1)

    def test_failed_statement_does_not_abort_transaction(self):
        self.db.execute("BEGIN")
        self.db.execute("INSERT INTO t VALUES (2, 'two')")
        with self.assertRaises(ConstraintError):
            self.db.execute("INSERT INTO t VALUES (2, 'dup')")
        self.assertTrue(self.db.in_transaction)
        self.assertEqual(self.count(), 2)
        with self.assertRaises(ConstraintError):
            self.db.execute("INSERT INTO t VALUES (5, 'a'), (5, 'b')")
        self.assertEqual(self.count(), 2)
        self.db.execute("COMMIT")
        self.assertEqual(self.count(), 2)
        self.assertEqual(self.db.execute("SELECT name FROM t WHERE id = 2").rows, [("two",)])

    def test_multi_statement_script_inside_transaction(self):
        self.db.executescript("BEGIN; INSERT INTO t VALUES (2, 'two'); INSERT INTO t VALUES (3, 'three');")
        self.assertTrue(self.db.in_transaction)
        self.assertEqual(self.count(), 3)
        self.db.execute("ROLLBACK")
        self.assertEqual(self.count(), 1)

    def test_rollback_restores_unique_constraint_state(self):
        self.db.execute("CREATE TABLE u (id INT PRIMARY KEY, email_id INT UNIQUE)")
        self.db.execute("BEGIN")
        self.db.execute("INSERT INTO u VALUES (1, 100)")
        self.db.execute("ROLLBACK")
        self.db.execute("INSERT INTO u VALUES (2, 100)")  # would fail if the rolled-back key stayed indexed
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM u").rows[0][0], 1)

    def test_close_rolls_back_open_transaction(self):
        db = Database(":memory:")
        db.execute("CREATE TABLE t (id INT)")
        db.execute("BEGIN")
        db.execute("INSERT INTO t VALUES (1)")
        db.close()
        self.assertFalse(db.in_transaction)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self._tmp.name) / "test.quarry")

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_close_reopen(self):
        db = Database(self.path)
        db.executescript(
            """
            CREATE TABLE users (id INT PRIMARY KEY, name TEXT NOT NULL, score INT);
            CREATE INDEX idx_score ON users (score);
            INSERT INTO users VALUES (1, 'alice', 10), (2, 'bob', 20), (3, 'carol', 30);
            """
        )
        db.close()

        again = Database(self.path)
        self.assertEqual(again.tables(), ["users"])
        self.assertEqual(again.execute("SELECT name FROM users ORDER BY id").rows, [("alice",), ("bob",), ("carol",)])
        self.assertEqual(again.execute("SELECT name FROM users WHERE id = 2").rows, [("bob",)])
        self.assertEqual(again.execute("SELECT name FROM users WHERE score = 30").rows, [("carol",)])
        schema = again.schema()["users"]
        self.assertEqual(len(schema), 3)
        again.close()

    def test_mutations_persist(self):
        db = Database(self.path)
        db.execute("CREATE TABLE t (id INT PRIMARY KEY, v INT)")
        db.execute("INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)")
        db.execute("UPDATE t SET v = v * 2 WHERE id >= 2")
        db.execute("DELETE FROM t WHERE id = 1")
        db.close()

        again = Database(self.path)
        self.assertEqual(again.execute("SELECT id, v FROM t ORDER BY id").rows, [(2, 40), (3, 60)])
        again.close()

    def test_many_rows_survive_reopen(self):
        db = Database(self.path)
        db.execute("CREATE TABLE big (id INT PRIMARY KEY, payload TEXT)")
        values = ", ".join(f"({i}, '{'y' * 100}')" for i in range(400))
        db.execute(f"INSERT INTO big VALUES {values}")
        expected_count = db.execute("SELECT COUNT(*) FROM big").rows[0][0]
        expected_sum = db.execute("SELECT SUM(id) FROM big").rows[0][0]
        db.close()

        again = Database(self.path)
        self.assertEqual(again.execute("SELECT COUNT(*) FROM big").rows[0][0], expected_count)
        self.assertEqual(again.execute("SELECT SUM(id) FROM big").rows[0][0], expected_sum)
        self.assertEqual(again.execute("SELECT payload FROM big WHERE id = 399").rows, [("y" * 100,)])
        again.close()

    def test_rolled_back_changes_not_persisted(self):
        db = Database(self.path)
        db.execute("CREATE TABLE t (id INT)")
        db.execute("INSERT INTO t VALUES (1)")
        db.execute("BEGIN")
        db.execute("INSERT INTO t VALUES (2)")
        db.execute("ROLLBACK")
        db.close()

        again = Database(self.path)
        self.assertEqual(again.execute("SELECT COUNT(*) FROM t").rows[0][0], 1)
        again.close()

    def test_uncommitted_transaction_is_invisible_to_other_reader(self):
        writer = Database(self.path)
        writer.execute("CREATE TABLE t (id INT)")
        writer.execute("INSERT INTO t VALUES (1)")
        writer.execute("BEGIN")
        writer.execute("INSERT INTO t VALUES (2)")
        reader = Database(self.path)
        self.assertEqual(reader.execute("SELECT COUNT(*) FROM t").rows[0][0], 1)
        reader.close()
        writer.execute("COMMIT")
        reader2 = Database(self.path)
        self.assertEqual(reader2.execute("SELECT COUNT(*) FROM t").rows[0][0], 2)
        reader2.close()
        writer.close()

    def test_wal_is_empty_after_clean_commit(self):
        db = Database(self.path)
        db.execute("CREATE TABLE t (id INT)")
        db.execute("INSERT INTO t VALUES (1)")
        db.close()
        wal = Path(wal_path_for(self.path))
        self.assertTrue(wal.exists())
        self.assertEqual(wal.stat().st_size, 0)


class CrashRecoveryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self._tmp.name) / "crash.quarry")
        db = Database(self.path)
        db.executescript("CREATE TABLE t (id INT PRIMARY KEY, name TEXT); INSERT INTO t VALUES (1, 'one'), (2, 'two');")
        db.close()

    def tearDown(self):
        self._tmp.cleanup()

    def test_commit_interrupted_before_data_write_is_redone_from_wal(self):
        db = Database(self.path)
        db.execute("BEGIN")
        db.execute("INSERT INTO t VALUES (3, 'three')")
        db.execute("UPDATE t SET name = 'ONE' WHERE id = 1")
        tx = db._txn
        assert tx is not None

        # Simulate power loss right after the WAL was fsynced but before data pages were written
        original_write = db.pager.write_page

        def broken_write(page_no, data):
            raise OSError("simulated crash while writing data file")

        db.pager.write_page = broken_write  # type: ignore[method-assign]
        with self.assertRaises(OSError):
            tx.commit()
        db.pager.write_page = original_write  # type: ignore[method-assign]
        # leave _txn pointing at the failed transaction and simply abandon the handle
        db._txn = None
        db.pager.close()

        wal = Path(wal_path_for(self.path))
        self.assertGreater(wal.stat().st_size, 0, "WAL must still hold the committed transaction")

        recovered = Database(self.path)
        self.assertEqual(recovered.execute("SELECT id, name FROM t ORDER BY id").rows, [(1, "ONE"), (2, "two"), (3, "three")])
        self.assertEqual(wal.stat().st_size, 0, "WAL is truncated after recovery")
        # the database remains fully usable afterwards
        recovered.execute("INSERT INTO t VALUES (4, 'four')")
        self.assertEqual(recovered.execute("SELECT COUNT(*) FROM t").rows[0][0], 4)
        recovered.close()

    def test_uncommitted_wal_records_are_ignored(self):
        # write a page image to the WAL without a commit record
        pager = Pager(self.path)
        txn = Transaction(pager, wal_path_for(self.path))
        page = txn.allocate_page()
        txn.write_page(page, bytes([1]) * 4096)
        from quarry.storage.wal import append_commit

        wal = Path(wal_path_for(self.path))
        # craft an uncommitted page record only
        import struct

        payload = struct.pack("<QBI", 424242, 1, page) + bytes([2]) * 4096
        with open(wal, "ab") as handle:
            handle.write(struct.pack("<I", len(payload)))
            handle.write(payload)
        pages_before = pager.page_count
        pager.close()

        db = Database(self.path)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM t").rows[0][0], 2)
        db.close()
        self.assertEqual(Path(self.path).stat().st_size, pages_before * 4096)

    def test_torn_wal_tail_does_not_prevent_opening(self):
        with open(wal_path_for(self.path), "ab") as handle:
            handle.write(b"\x00\x00\x00\xffgarbage")
        db = Database(self.path)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM t").rows[0][0], 2)
        db.close()


if __name__ == "__main__":
    unittest.main()
