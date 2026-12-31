"""On-disk B+ tree index mapping integer keys to row ids.

Keys are pairs ``(key, rid)`` ordered lexicographically so duplicate column
values are supported: every leaf entry is ``key:i64, rid:u64`` (16 bytes) and
separators in internal pages are complete ``(key, rid)`` entries plus the page
number of the child on their left.

Page layout::

    leaf:     type=2 (u8) | count u16 | next_leaf u32 | entries [16B each]
              entries: key i64, rid u64
    internal: type=3 (u8) | count u16 | right_child u32 | entries [20B each]
              entries: sep key i64, sep rid u64, left_child u32

Search descends with ``bisect_right`` over the separators and ends in the leaf
whose range contains the target.  Inserts split full leaves and internal
pages.  Deletes are lazy: the entry is removed from its leaf but the tree is
not rebalanced, which keeps deletes cheap and does not affect routing because
separators only ever move *down* relative to the remaining entries.
"""

from __future__ import annotations

import bisect
import struct
from typing import Iterator

from ..errors import StorageError
from .pager import PAGE_SIZE

LEAF_PAGE = 2
INTERNAL_PAGE = 3
HDR = 8
_LEAF_HDR = struct.Struct("<BHI")  # type, count, next_leaf
_INT_HDR = struct.Struct("<BHI")  # type, count, right_child
_LEAF_ENTRY = struct.Struct("<qQ")  # key, rid
_INT_ENTRY = struct.Struct("<qQI")  # sep key, sep rid, left_child

LEAF_MAX = (PAGE_SIZE - HDR) // _LEAF_ENTRY.size
INT_MAX = (PAGE_SIZE - HDR) // _INT_ENTRY.size

Entry = tuple[int, int]


def _read_leaf(buf: bytes | bytearray) -> list[Entry]:
    count = _LEAF_HDR.unpack_from(buf, 0)[1]
    return [_LEAF_ENTRY.unpack_from(buf, HDR + i * 16) for i in range(count)]


def _write_leaf(buf: bytearray, entries: list[Entry], next_leaf: int) -> None:
    buf[:] = bytes(PAGE_SIZE)
    _LEAF_HDR.pack_into(buf, 0, LEAF_PAGE, len(entries), next_leaf)
    for i, (key, rid) in enumerate(entries):
        _LEAF_ENTRY.pack_into(buf, HDR + i * 16, key, rid)


def _leaf_next(buf: bytes | bytearray) -> int:
    return _LEAF_HDR.unpack_from(buf, 0)[2]


def _read_internal(buf: bytes | bytearray) -> tuple[list[Entry], list[int]]:
    _, count, right = _INT_HDR.unpack_from(buf, 0)
    seps: list[Entry] = []
    children: list[int] = []
    for i in range(count):
        key, rid, child = _INT_ENTRY.unpack_from(buf, HDR + i * 20)
        seps.append((key, rid))
        children.append(child)
    children.append(right)
    return seps, children


def _write_internal(buf: bytearray, seps: list[Entry], children: list[int]) -> None:
    if len(children) != len(seps) + 1:
        raise StorageError("internal node needs one more child than separators")
    buf[:] = bytes(PAGE_SIZE)
    _INT_HDR.pack_into(buf, 0, INTERNAL_PAGE, len(seps), children[-1])
    for i, (key, rid) in enumerate(seps):
        _INT_ENTRY.pack_into(buf, HDR + i * 20, key, rid, children[i])


class BTree:
    """A B+ tree stored in pages of ``store``; ``root_page`` lives in the catalog."""

    def __init__(self, store, root_page: int) -> None:
        self.store = store
        self.root_page = root_page

    # ----------------------------------------------------------------- create
    @staticmethod
    def create(store) -> "BTree":
        page = store.allocate_page()
        buf = bytearray(PAGE_SIZE)
        _write_leaf(buf, [], 0)
        store.write_page(page, buf)
        return BTree(store, page)

    # ---------------------------------------------------------------- helpers
    def _find_leaf_page(self, target: Entry) -> int:
        page = self.root_page
        while True:
            buf = self.store.read_page(page)
            ptype = buf[0]
            if ptype == LEAF_PAGE:
                return page
            if ptype != INTERNAL_PAGE:
                raise StorageError(f"page {page} is not a B+ tree page")
            seps, children = _read_internal(buf)
            page = children[bisect.bisect_right(seps, target)]

    def _leftmost_leaf(self) -> int:
        page = self.root_page
        while True:
            buf = self.store.read_page(page)
            if buf[0] == LEAF_PAGE:
                return page
            if buf[0] != INTERNAL_PAGE:
                raise StorageError(f"page {page} is not a B+ tree page")
            _, children = _read_internal(buf)
            page = children[0]

    # ----------------------------------------------------------------- insert
    def insert(self, key: int, rid: int) -> None:
        result = self._insert_rec(self.root_page, (key, rid))
        if result is None:
            return
        sep, new_child = result
        new_root = self.store.allocate_page()
        buf = bytearray(PAGE_SIZE)
        _write_internal(buf, [sep], [self.root_page, new_child])
        self.store.write_page(new_root, buf)
        self.root_page = new_root

    def _insert_rec(self, page: int, entry: Entry) -> tuple[Entry, int] | None:
        buf = bytearray(self.store.read_page(page))
        ptype = buf[0]
        if ptype == LEAF_PAGE:
            entries = _read_leaf(buf)
            idx = bisect.bisect_left(entries, entry)
            if idx < len(entries) and entries[idx] == entry:
                return None  # already there
            entries.insert(idx, entry)
            if len(entries) <= LEAF_MAX:
                _write_leaf(buf, entries, _leaf_next(buf))
                self.store.write_page(page, buf)
                return None
            mid = len(entries) // 2
            right = entries[mid:]
            left = entries[:mid]
            new_page = self.store.allocate_page()
            rbuf = bytearray(PAGE_SIZE)
            _write_leaf(rbuf, right, _leaf_next(buf))
            _write_leaf(buf, left, new_page)
            self.store.write_page(new_page, rbuf)
            self.store.write_page(page, buf)
            return right[0], new_page
        if ptype == INTERNAL_PAGE:
            seps, children = _read_internal(buf)
            idx = bisect.bisect_right(seps, entry)
            result = self._insert_rec(children[idx], entry)
            if result is None:
                return None
            sep, new_child = result
            seps.insert(idx, sep)
            children.insert(idx + 1, new_child)
            if len(seps) <= INT_MAX:
                _write_internal(buf, seps, children)
                self.store.write_page(page, buf)
                return None
            mid = len(seps) // 2
            up = seps[mid]
            new_page = self.store.allocate_page()
            rbuf = bytearray(PAGE_SIZE)
            _write_internal(rbuf, seps[mid + 1 :], children[mid + 1 :])
            _write_internal(buf, seps[:mid], children[: mid + 1])
            self.store.write_page(new_page, rbuf)
            self.store.write_page(page, buf)
            return up, new_page
        raise StorageError(f"page {page} is not a B+ tree page")

    # ----------------------------------------------------------------- delete
    def delete(self, key: int, rid: int) -> bool:
        target = (key, rid)
        page = self._find_leaf_page(target)
        buf = bytearray(self.store.read_page(page))
        entries = _read_leaf(buf)
        idx = bisect.bisect_left(entries, target)
        if idx >= len(entries) or entries[idx] != target:
            return False
        del entries[idx]
        _write_leaf(buf, entries, _leaf_next(buf))
        self.store.write_page(page, buf)
        return True

    # ------------------------------------------------------------------ scans
    def iter_range(
        self,
        lo: int | None = None,
        hi: int | None = None,
        lo_inc: bool = True,
        hi_inc: bool = True,
    ) -> Iterator[Entry]:
        """Yield ``(key, rid)`` entries with ``lo <= key <= hi`` in key order."""
        if lo is None:
            page = self._leftmost_leaf()
        else:
            page = self._find_leaf_page((lo, 0))
        while page:
            buf = self.store.read_page(page)
            if buf[0] != LEAF_PAGE:
                raise StorageError(f"page {page} is not a B+ tree leaf")
            for entry in _read_leaf(buf):
                key = entry[0]
                if lo is not None and (key < lo or (key == lo and not lo_inc)):
                    continue
                if hi is not None and (key > hi or (key == hi and not hi_inc)):
                    return
                yield entry
            page = _leaf_next(buf)

    def lookup(self, key: int) -> list[int]:
        return [rid for _, rid in self.iter_range(key, key)]

    def has_key(self, key: int) -> bool:
        for _ in self.iter_range(key, key):
            return True
        return False

    def scan_all(self) -> Iterator[Entry]:
        return self.iter_range()
