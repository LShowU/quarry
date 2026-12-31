import os
import random
import struct
import tempfile
import unittest
from pathlib import Path

from quarry.errors import StorageError
from quarry.storage.btree import BTree
from quarry.storage.heap import (
    HeapFile,
    heap_delete,
    heap_get,
    heap_insert,
    heap_scan,
    init_heap_page,
    pack_rid,
    unpack_rid,
)
from quarry.storage.pager import (
    CATALOG_PAGE,
    PAGE_SIZE,
    Pager,
    check_header,
    init_database_pages,
    read_catalog_page,
)
from quarry.storage.txn import Transaction
from quarry.storage.wal import KIND_COMMIT, KIND_PAGE, append_commit, read_wal, recover_wal, wal_path_for


def memory_db():
    pager = Pager(None)
    init_database_pages(pager, b"{}")
    return pager


class PagerTests(unittest.TestCase):
    def test_memory_pager_roundtrip(self):
        pager = Pager(None)
        self.assertEqual(pager.page_count, 0)
        page = pager.allocate_page()
        self.assertEqual(page, 0)
        pager.write_page(0, b"x" * PAGE_SIZE)
        self.assertEqual(pager.read_page(0), b"x" * PAGE_SIZE)
        self.assertEqual(pager.page_count, 1)
        with self.assertRaises(StorageError):
            pager.read_page(5)

    def test_wrong_page_size_rejected(self):
        pager = Pager(None)
        with self.assertRaises(StorageError):
            pager.write_page(0, b"short")

    def test_file_pager_persists_pages(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "p.quarry"
            pager = Pager(path)
            init_database_pages(pager, b'{"a":1}')
            init_database_pages  # silence unused warning
            heap_page = pager.allocate_page()
            pager.write_page(heap_page, bytes([7]) * PAGE_SIZE)
            pager.flush()
            pager.close()
            reopened = Pager(path)
            check_header(reopened)
            self.assertEqual(read_catalog_page(reopened), b'{"a":1}')
            self.assertEqual(reopened.read_page(heap_page), bytes([7]) * PAGE_SIZE)
            reopened.close()

    def test_bad_magic_detected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.quarry"
            pager = Pager(path)
            pager.write_page(0, b"NOPE" * (PAGE_SIZE // 4))
            pager.flush()
            with self.assertRaises(StorageError):
                check_header(pager)
            pager.close()

    def test_catalog_page_roundtrip_and_limit(self):
        pager = memory_db()
        from quarry.storage.pager import write_catalog_page

        write_catalog_page(pager, b"hello")
        self.assertEqual(read_catalog_page(pager), b"hello")
        with self.assertRaises(StorageError):
            write_catalog_page(pager, b"x" * 5000)


class HeapPageTests(unittest.TestCase):
    def setUp(self):
        self.buf = bytearray(PAGE_SIZE)
        init_heap_page(self.buf)

    def test_insert_get_delete(self):
        slot = heap_insert(self.buf, b"hello")
        self.assertEqual(slot, 0)
        self.assertEqual(heap_get(self.buf, 0), b"hello")
        self.assertTrue(heap_delete(self.buf, 0))
        self.assertIsNone(heap_get(self.buf, 0))
        self.assertFalse(heap_delete(self.buf, 0))
        self.assertFalse(heap_delete(self.buf, 99))

    def test_tombstone_slot_is_reused(self):
        heap_insert(self.buf, b"aaaa")
        heap_insert(self.buf, b"bbbb")
        heap_delete(self.buf, 0)
        slot = heap_insert(self.buf, b"cc")
        self.assertEqual(slot, 0)
        self.assertEqual(heap_get(self.buf, 0), b"cc")
        self.assertEqual(heap_get(self.buf, 1), b"bbbb")

    def test_scan_skips_deleted(self):
        for text in (b"a", b"b", b"c"):
            heap_insert(self.buf, text)
        heap_delete(self.buf, 1)
        self.assertEqual(list(heap_scan(self.buf)), [(0, b"a"), (2, b"c")])

    def test_page_fills_up(self):
        count = 0
        while heap_insert(self.buf, b"x" * 200) is not None:
            count += 1
        self.assertGreater(count, 10)
        self.assertLess(count, 30)
        # nothing fits any more, but existing rows are intact
        self.assertEqual(heap_get(self.buf, count - 1), b"x" * 200)
        self.assertIsNone(heap_insert(self.buf, b"y" * 200))

    def test_rid_packing(self):
        self.assertEqual(unpack_rid(pack_rid((7, 3))), (7, 3))
        self.assertEqual(pack_rid((1, 0)), 1 << 16)


class HeapFileTests(unittest.TestCase):
    def test_insert_scan_delete_across_pages(self):
        pager = memory_db()
        txn = Transaction(pager)
        first, last = HeapFile.create(txn)
        heap = HeapFile(txn, first, last)
        rows = [f"row-{i:04d}-".encode() + b"z" * 300 for i in range(50)]
        rids = [heap.insert(data) for data in rows]
        pages_used = {p for p, _ in rids}
        self.assertGreater(len(pages_used), 1)
        self.assertGreater(heap.last_page, first)
        scanned = list(heap.scan())
        self.assertEqual([data for _, data in scanned], rows)
        # delete every third row
        for i in range(0, 50, 3):
            self.assertTrue(heap.delete(rids[i]))
        remaining = [data for _, data in heap.scan()]
        self.assertEqual(remaining, [rows[i] for i in range(50) if i % 3 != 0])
        # get on missing page / wrong rid
        self.assertIsNone(heap.get((0, 0)))
        self.assertIsNone(heap.get((99999, 0)))
        txn.commit()

    def test_update_moves_row(self):
        pager = memory_db()
        txn = Transaction(pager)
        first, last = HeapFile.create(txn)
        heap = HeapFile(txn, first, last)
        rid = heap.insert(b"old")
        new_rid = heap.update(rid, b"new")
        self.assertIsNotNone(new_rid)
        self.assertEqual(heap.get(new_rid), b"new")
        self.assertEqual(heap.get(rid), b"new")  # same slot may be reused
        self.assertIsNone(heap.update((first, 500), b"x"))

    def test_row_too_large(self):
        pager = memory_db()
        txn = Transaction(pager)
        first, last = HeapFile.create(txn)
        heap = HeapFile(txn, first, last)
        with self.assertRaises(StorageError):
            heap.insert(b"x" * PAGE_SIZE)


class BTreeTests(unittest.TestCase):
    def setUp(self):
        self.pager = memory_db()
        self.txn = Transaction(self.pager)
        self.tree = BTree.create(self.txn)

    def test_insert_lookup(self):
        self.tree.insert(5, 100)
        self.tree.insert(3, 300)
        self.assertEqual(self.tree.lookup(5), [100])
        self.assertEqual(self.tree.lookup(3), [300])
        self.assertEqual(self.tree.lookup(4), [])
        self.assertTrue(self.tree.has_key(5))
        self.assertFalse(self.tree.has_key(4))

    def test_duplicate_keys_keep_all_rids(self):
        for rid in (7, 3, 9):
            self.tree.insert(42, rid)
        self.assertEqual(sorted(self.tree.lookup(42)), [3, 7, 9])
        self.assertEqual(list(self.tree.iter_range()), [(42, 3), (42, 7), (42, 9)])

    def test_insert_same_entry_twice_is_ignored(self):
        self.tree.insert(1, 1)
        self.tree.insert(1, 1)
        self.assertEqual(list(self.tree.iter_range()), [(1, 1)])

    def test_many_keys_split_and_scan_sorted(self):
        rng = random.Random(7)
        model = set()
        for _ in range(1200):
            key = rng.randint(0, 400)
            rid = rng.randint(1, 10**6)
            self.tree.insert(key, rid)
            model.add((key, rid))
        self.assertEqual(list(self.tree.iter_range()), sorted(model))

    def test_delete_existing_and_missing(self):
        for k in range(0, 50, 2):
            self.tree.insert(k, k + 1)
        self.assertTrue(self.tree.delete(10, 11))
        self.assertFalse(self.tree.delete(10, 11))
        self.assertFalse(self.tree.delete(11, 12))
        self.assertEqual(self.tree.lookup(10), [])
        self.assertEqual(self.tree.lookup(12), [13])
        # a long run of deletes leaves the tree usable
        for k in range(0, 50, 2):
            if k == 10:
                self.assertFalse(self.tree.delete(k, k + 1))
            else:
                self.assertTrue(self.tree.delete(k, k + 1))
        self.assertEqual(list(self.tree.iter_range()), [])
        self.tree.insert(77, 1)
        self.assertEqual(self.tree.lookup(77), [1])

    def test_range_bounds(self):
        for k in range(1, 21):
            self.tree.insert(k, k)
        self.assertEqual([k for k, _ in self.tree.iter_range(5, 8)], [5, 6, 7, 8])
        self.assertEqual([k for k, _ in self.tree.iter_range(5, 8, lo_inc=False)], [6, 7, 8])
        self.assertEqual([k for k, _ in self.tree.iter_range(5, 8, hi_inc=False)], [5, 6, 7])
        self.assertEqual([k for k, _ in self.tree.iter_range(None, 3)], [1, 2, 3])
        self.assertEqual([k for k, _ in self.tree.iter_range(18, None)], [18, 19, 20])
        self.assertEqual(list(self.tree.iter_range(30, 40)), [])

    def test_root_splits_and_stays_persistent(self):
        for k in range(3000):
            self.tree.insert(k, k)
        self.assertNotEqual(self.tree.root_page, 1)  # split happened
        self.assertEqual(len(list(self.tree.iter_range())), 3000)
        # reopen from the same root page inside a fresh transaction
        self.txn.commit()
        txn2 = Transaction(self.pager)
        tree2 = BTree(txn2, self.tree.root_page)
        self.assertEqual(len(list(tree2.iter_range())), 3000)
        self.assertEqual(tree2.lookup(2999), [2999])


class TransactionTests(unittest.TestCase):
    def test_commit_writes_pages(self):
        pager = memory_db()
        txn = Transaction(pager)
        page = txn.allocate_page()
        txn.write_page(page, bytes([9]) * PAGE_SIZE)
        self.assertEqual(pager.page_count, 2)  # not visible yet
        txn.commit()
        self.assertEqual(pager.page_count, 3)
        self.assertEqual(pager.read_page(page), bytes([9]) * PAGE_SIZE)

    def test_rollback_discards_changes(self):
        pager = memory_db()
        txn = Transaction(pager)
        txn.write_page(CATALOG_PAGE, bytes([1]) * PAGE_SIZE)
        txn.rollback()
        self.assertNotEqual(pager.read_page(CATALOG_PAGE), bytes([1]) * PAGE_SIZE)
        self.assertTrue(txn.closed)

    def test_dirty_flag(self):
        pager = memory_db()
        txn = Transaction(pager)
        self.assertFalse(txn.dirty)
        txn.write_page(CATALOG_PAGE, bytes(PAGE_SIZE))
        self.assertTrue(txn.dirty)

    def test_savepoint_restore(self):
        pager = memory_db()
        txn = Transaction(pager)
        before = txn.read_page(CATALOG_PAGE)
        snap = txn.savepoint()
        new_page = txn.allocate_page()
        txn.write_page(CATALOG_PAGE, bytes([5]) * PAGE_SIZE)
        txn.restore(snap)
        self.assertEqual(txn.read_page(CATALOG_PAGE), before)
        self.assertEqual(txn.page_count, 2)
        with self.assertRaises(StorageError):
            txn.read_page(new_page)

    def test_write_beyond_end_rejected(self):
        pager = memory_db()
        txn = Transaction(pager)
        with self.assertRaises(StorageError):
            txn.write_page(50, bytes(PAGE_SIZE))

    def test_closed_transaction_commit_fails(self):
        pager = memory_db()
        txn = Transaction(pager)
        txn.rollback()
        with self.assertRaises(StorageError):
            txn.commit()


class WalTests(unittest.TestCase):
    def test_append_and_read(self):
        with tempfile.TemporaryDirectory() as td:
            wal = Path(td) / "x.wal"
            page = bytes([3]) * PAGE_SIZE
            append_commit(wal, 1, {2: page})
            records = read_wal(wal)
            self.assertEqual([(txid, kind) for txid, kind, _, _ in records], [(1, KIND_PAGE), (1, KIND_COMMIT)])

    def test_recovery_replays_committed_only(self):
        with tempfile.TemporaryDirectory() as td:
            wal = Path(td) / "x.wal"
            good = bytes([1]) * PAGE_SIZE
            bad = bytes([2]) * PAGE_SIZE
            append_commit(wal, 1, {3: good})
            # transaction 2: page record without a commit record
            payload = struct.pack("<QBI", 2, KIND_PAGE, 3) + bad
            with open(wal, "ab") as handle:
                handle.write(struct.pack("<I", len(payload)))
                handle.write(payload)
            pager = Pager(None)
            while pager.page_count <= 3:
                pager.allocate_page()
            applied = recover_wal(pager, wal)
            self.assertEqual(applied, 1)
            self.assertEqual(pager.read_page(3), good)
            self.assertEqual(wal.stat().st_size, 0)

    def test_torn_tail_is_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            wal = Path(td) / "x.wal"
            append_commit(wal, 1, {2: bytes([7]) * PAGE_SIZE})
            with open(wal, "ab") as handle:
                handle.write(struct.pack("<I", 999) + b"partial")
            pager = memory_db()
            self.assertEqual(recover_wal(pager, wal), 1)
            self.assertEqual(pager.read_page(2), bytes([7]) * PAGE_SIZE)

    def test_missing_wal_is_noop(self):
        with tempfile.TemporaryDirectory() as td:
            pager = memory_db()
            self.assertEqual(recover_wal(pager, Path(td) / "nope.wal"), 0)

    def test_file_db_commit_uses_wal_then_empties_it(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "db.quarry"
            pager = Pager(db_path)
            init_database_pages(pager, b"{}")
            txn = Transaction(pager, wal_path_for(db_path))
            page = txn.allocate_page()
            txn.write_page(page, bytes([4]) * PAGE_SIZE)
            txn.commit()
            self.assertEqual(wal_path_for(db_path).stat().st_size, 0)
            self.assertEqual(pager.read_page(page), bytes([4]) * PAGE_SIZE)
            pager.close()


if __name__ == "__main__":
    unittest.main()
