"""On-disk B+ tree index mapping variable-length byte keys to row ids.

This is the byte-key counterpart of :mod:`quarry.storage.btree`.  It reuses the
same pager and page allocator, but its pages use a slotted layout so keys of
different lengths (the encoded values of a composite index) fit together::

    leaf:     type=4 (u8) | count u16 | next_leaf u32 | reserved u8 |
              slot array of (offset u16, length u16) * count |
              entries packed from the back, each ``key bytes + rid u64``
    internal: type=5 (u8) | count u16 | right_child u32 | reserved u8 |
              slot array of (offset u16, length u16) * count |
              separators packed from the back, each
              ``key bytes + rid u64 + left_child u32``

Entries are ordered by ``(key, rid)`` so duplicate column values (and NULLs,
which are encoded with a leading ``0x00`` tag) are all stored.  Inserts split
full leaves and internal pages by byte size; deletes are lazy, exactly like the
int64 tree.
"""

from __future__ import annotations

import bisect
import struct
from typing import Iterator

from ..errors import StorageError
from .pager import PAGE_SIZE

KEY_LEAF_PAGE = 4
KEY_INTERNAL_PAGE = 5
HDR = 8
_LEAF_HDR = struct.Struct("<BHI")  # type, count, next_leaf
_INT_HDR = struct.Struct("<BHI")  # type, count, right_child
_SLOT = struct.Struct("<HH")
_RID = struct.Struct("<Q")
_CHILD = struct.Struct("<I")
_MAX_RID = (1 << 64) - 1

Entry = tuple[bytes, int]


def _leaf_entry_size(key: bytes) -> int:
    return 4 + len(key) + 8  # slot + key + rid


def _int_entry_size(key: bytes) -> int:
    return 4 + len(key) + 12  # slot + key + rid + left child


def _read_leaf(buf: bytes | bytearray) -> tuple[list[Entry], int]:
    _, count, next_leaf = _LEAF_HDR.unpack_from(buf, 0)
    entries: list[Entry] = []
    for i in range(count):
        off, length = _SLOT.unpack_from(buf, HDR + 4 * i)
        if length < 8:
            raise StorageError("corrupt byte-key leaf entry")
        data = bytes(buf[off : off + length])
        key = data[:-8]
        rid = _RID.unpack(data[-8:])[0]
        entries.append((key, rid))
    return entries, next_leaf


def _write_leaf(buf: bytearray, entries: list[Entry], next_leaf: int) -> None:
    buf[:] = bytes(PAGE_SIZE)
    _LEAF_HDR.pack_into(buf, 0, KEY_LEAF_PAGE, len(entries), next_leaf)
    pos = PAGE_SIZE
    for i, (key, rid) in enumerate(entries):
        data = key + _RID.pack(rid)
        pos -= len(data)
        if pos < HDR + 4 * (i + 1):
            raise StorageError(f"index key of {len(key)} bytes does not fit in a page")
        buf[pos : pos + len(data)] = data
        _SLOT.pack_into(buf, HDR + 4 * i, pos, len(data))


def _read_internal(buf: bytes | bytearray) -> tuple[list[Entry], list[int]]:
    _, count, right = _INT_HDR.unpack_from(buf, 0)
    seps: list[Entry] = []
    children: list[int] = []
    for i in range(count):
        off, length = _SLOT.unpack_from(buf, HDR + 4 * i)
        if length < 12:
            raise StorageError("corrupt byte-key internal entry")
        data = bytes(buf[off : off + length])
        key = data[:-12]
        rid = _RID.unpack(data[-12:-4])[0]
        child = _CHILD.unpack(data[-4:])[0]
        seps.append((key, rid))
        children.append(child)
    children.append(right)
    return seps, children


def _write_internal(buf: bytearray, seps: list[Entry], children: list[int]) -> None:
    if len(children) != len(seps) + 1:
        raise StorageError("internal node needs one more child than separators")
    buf[:] = bytes(PAGE_SIZE)
    _INT_HDR.pack_into(buf, 0, KEY_INTERNAL_PAGE, len(seps), children[-1])
    pos = PAGE_SIZE
    for i, (key, rid) in enumerate(seps):
        data = key + _RID.pack(rid) + _CHILD.pack(children[i])
        pos -= len(data)
        if pos < HDR + 4 * (i + 1):
            raise StorageError(f"index separator of {len(key)} bytes does not fit in a page")
        buf[pos : pos + len(data)] = data
        _SLOT.pack_into(buf, HDR + 4 * i, pos, len(data))


def _choose_leaf_split(entries: list[Entry]) -> int:
    sizes = [_leaf_entry_size(key) for key, _ in entries]
    best: tuple[int, int] | None = None
    for m in range(1, len(entries)):
        left = HDR + sum(sizes[:m])
        right = HDR + sum(sizes[m:])
        if left <= PAGE_SIZE and right <= PAGE_SIZE:
            score = max(left, right)
            if best is None or score < best[0]:
                best = (score, m)
    if best is None:
        raise StorageError("index key too large to split a leaf page")
    return best[1]


def _choose_internal_split(seps: list[Entry]) -> int:
    sizes = [_int_entry_size(key) for key, _ in seps]
    best: tuple[int, int] | None = None
    for m in range(1, len(seps)):
        left = HDR + sum(sizes[:m])
        right = HDR + sum(sizes[m + 1 :])
        if left <= PAGE_SIZE and right <= PAGE_SIZE:
            score = max(left, right)
            if best is None or score < best[0]:
                best = (score, m)
    if best is None:
        raise StorageError("index key too large to split an internal page")
    return best[1]


class KeyTree:
    """A B+ tree of variable-length byte keys stored in pages of ``store``."""

    def __init__(self, store, root_page: int) -> None:
        self.store = store
        self.root_page = root_page

    # ----------------------------------------------------------------- create
    @staticmethod
    def create(store) -> "KeyTree":
        page = store.allocate_page()
        buf = bytearray(PAGE_SIZE)
        _write_leaf(buf, [], 0)
        store.write_page(page, buf)
        return KeyTree(store, page)

    # ---------------------------------------------------------------- helpers
    def _find_leaf_page(self, target: Entry) -> int:
        page = self.root_page
        while True:
            buf = self.store.read_page(page)
            ptype = buf[0]
            if ptype == KEY_LEAF_PAGE:
                return page
            if ptype != KEY_INTERNAL_PAGE:
                raise StorageError(f"page {page} is not a byte-key B+ tree page")
            seps, children = _read_internal(buf)
            page = children[bisect.bisect_right(seps, target)]

    def _leftmost_leaf(self) -> int:
        page = self.root_page
        while True:
            buf = self.store.read_page(page)
            if buf[0] == KEY_LEAF_PAGE:
                return page
            if buf[0] != KEY_INTERNAL_PAGE:
                raise StorageError(f"page {page} is not a byte-key B+ tree page")
            _, children = _read_internal(buf)
            page = children[0]

    # ----------------------------------------------------------------- insert
    def insert(self, key: bytes, rid: int) -> None:
        result = self._insert_rec(self.root_page, (bytes(key), rid))
        if result is None:
            return
        sep, new_child = result
        new_root = self.store.allocate_page()
        buf = bytearray(PAGE_SIZE)
        _write_internal(buf, [sep], [self.root_page, new_child])
        self.store.write_page(new_root, buf)
        self.root_page = new_root

    def _insert_rec(self, page: int, entry: Entry) -> tuple[Entry, int] | None:
        buf = self.store.read_page(page)
        ptype = buf[0]
        if ptype == KEY_LEAF_PAGE:
            entries, next_leaf = _read_leaf(buf)
            idx = bisect.bisect_left(entries, entry)
            if idx < len(entries) and entries[idx] == entry:
                return None  # already there
            entries.insert(idx, entry)
            if HDR + sum(_leaf_entry_size(key) for key, _ in entries) <= PAGE_SIZE:
                out = bytearray(PAGE_SIZE)
                _write_leaf(out, entries, next_leaf)
                self.store.write_page(page, out)
                return None
            mid = _choose_leaf_split(entries)
            left, right = entries[:mid], entries[mid:]
            new_page = self.store.allocate_page()
            lbuf = bytearray(PAGE_SIZE)
            rbuf = bytearray(PAGE_SIZE)
            _write_leaf(lbuf, left, new_page)
            _write_leaf(rbuf, right, next_leaf)
            self.store.write_page(page, lbuf)
            self.store.write_page(new_page, rbuf)
            return right[0], new_page
        if ptype == KEY_INTERNAL_PAGE:
            seps, children = _read_internal(buf)
            idx = bisect.bisect_right(seps, entry)
            result = self._insert_rec(children[idx], entry)
            if result is None:
                return None
            sep, new_child = result
            seps.insert(idx, sep)
            children.insert(idx + 1, new_child)
            if HDR + sum(_int_entry_size(key) for key, _ in seps) <= PAGE_SIZE:
                out = bytearray(PAGE_SIZE)
                _write_internal(out, seps, children)
                self.store.write_page(page, out)
                return None
            mid = _choose_internal_split(seps)
            up = seps[mid]
            new_page = self.store.allocate_page()
            lbuf = bytearray(PAGE_SIZE)
            rbuf = bytearray(PAGE_SIZE)
            _write_internal(lbuf, seps[:mid], children[: mid + 1])
            _write_internal(rbuf, seps[mid + 1 :], children[mid + 1 :])
            self.store.write_page(page, lbuf)
            self.store.write_page(new_page, rbuf)
            return up, new_page
        raise StorageError(f"page {page} is not a byte-key B+ tree page")

    # ----------------------------------------------------------------- delete
    def delete(self, key: bytes, rid: int) -> bool:
        target = (bytes(key), rid)
        page = self._find_leaf_page(target)
        buf = self.store.read_page(page)
        entries, next_leaf = _read_leaf(buf)
        idx = bisect.bisect_left(entries, target)
        if idx >= len(entries) or entries[idx] != target:
            return False
        del entries[idx]
        out = bytearray(PAGE_SIZE)
        _write_leaf(out, entries, next_leaf)
        self.store.write_page(page, out)
        return True

    # ------------------------------------------------------------------ scans
    def iter_range(
        self,
        lo: bytes | None = None,
        hi: bytes | None = None,
        lo_inc: bool = True,
        hi_inc: bool = True,
    ) -> Iterator[Entry]:
        """Yield ``(key, rid)`` entries with ``lo <= key <= hi`` in key order."""
        if lo is not None and hi is not None and (lo > hi or (lo == hi and not (lo_inc and hi_inc))):
            return
        if lo is None:
            page = self._leftmost_leaf()
        else:
            page = self._find_leaf_page((lo, 0 if lo_inc else _MAX_RID))
        while True:
            buf = self.store.read_page(page)
            if buf[0] != KEY_LEAF_PAGE:
                raise StorageError(f"page {page} is not a byte-key B+ tree leaf")
            entries, next_leaf = _read_leaf(buf)
            for key, rid in entries:
                if lo is not None and (key < lo or (key == lo and not lo_inc)):
                    continue
                if hi is not None and (key > hi or (key == hi and not hi_inc)):
                    return
                yield key, rid
            if next_leaf == 0:
                return
            page = next_leaf

    def lookup(self, key: bytes) -> list[int]:
        return [rid for _key, rid in self.iter_range(key, key)]

    def has_key(self, key: bytes) -> bool:
        for _ in self.iter_range(key, key):
            return True
        return False

    def scan_all(self) -> Iterator[Entry]:
        return self.iter_range()
