"""Slotted heap pages and heap files.

A heap page is a 4096-byte page holding variable-length tuples::

    0      type = 1 (u8)
    1..2   slot_count (u16)
    3..4   free_end (u16)       start of the tuple area, grows downward
    5..8   next_page (u32)      next heap page in the chain, 0 = end
    9..11  reserved
    12..   slot array: (offset u16, length u16) * slot_count
    ...    tuple bytes from free_end up to 4096

A deleted slot is marked with ``length == 0``.  Its slot entry is reused by
the next insert, while tuple bytes of deleted rows are not compacted (space is
reclaimed only by whole new pages), which keeps row ids stable.
"""

from __future__ import annotations

import struct
from typing import Iterator

from ..errors import StorageError
from .pager import PAGE_SIZE

PAGE_TYPE_HEAP = 1
HEADER_SIZE = 12
_SLOT = struct.Struct("<HH")
_COUNT = struct.Struct("<H")
_FREE_END = struct.Struct("<H")
_NEXT = struct.Struct("<I")

RID = tuple[int, int]  # (page_no, slot_no)


def pack_rid(rid: RID) -> int:
    return (rid[0] << 16) | rid[1]


def unpack_rid(code: int) -> RID:
    return code >> 16, code & 0xFFFF


def init_heap_page(buf: bytearray) -> None:
    buf[:] = bytes(PAGE_SIZE)
    buf[0] = PAGE_TYPE_HEAP
    _COUNT.pack_into(buf, 1, 0)
    _FREE_END.pack_into(buf, 3, PAGE_SIZE)
    _NEXT.pack_into(buf, 5, 0)


def is_heap_page(buf: bytes | bytearray) -> bool:
    return buf[0] == PAGE_TYPE_HEAP


def slot_count(buf: bytes | bytearray) -> int:
    return _COUNT.unpack_from(buf, 1)[0]


def free_end(buf: bytes | bytearray) -> int:
    return _FREE_END.unpack_from(buf, 3)[0]


def heap_next(buf: bytes | bytearray) -> int:
    return _NEXT.unpack_from(buf, 5)[0]


def set_heap_next(buf: bytearray, page_no: int) -> None:
    _NEXT.pack_into(buf, 5, page_no)


def _slot(buf: bytes | bytearray, slot: int) -> tuple[int, int]:
    return _SLOT.unpack_from(buf, HEADER_SIZE + 4 * slot)


def _set_slot(buf: bytearray, slot: int, offset: int, length: int) -> None:
    _SLOT.pack_into(buf, HEADER_SIZE + 4 * slot, offset, length)


def heap_insert(buf: bytearray, data: bytes) -> int | None:
    """Insert ``data``; return its slot number, or ``None`` when the page is full."""
    count = slot_count(buf)
    end = free_end(buf)
    array_end = HEADER_SIZE + 4 * count
    # 1) reuse a tombstone slot when there is room for the tuple
    tombstone = -1
    for i in range(count):
        off, length = _slot(buf, i)
        if length == 0:
            tombstone = i
            break
    if tombstone >= 0:
        if end - array_end < len(data):
            return None
        new_end = end - len(data)
        buf[new_end : new_end + len(data)] = data
        _set_slot(buf, tombstone, new_end, len(data))
        _FREE_END.pack_into(buf, 3, new_end)
        return tombstone
    # 2) append a new slot + tuple
    if end - array_end < len(data) + 4:
        return None
    new_end = end - len(data)
    buf[new_end : new_end + len(data)] = data
    _set_slot(buf, count, new_end, len(data))
    _COUNT.pack_into(buf, 1, count + 1)
    _FREE_END.pack_into(buf, 3, new_end)
    return count


def heap_get(buf: bytes | bytearray, slot: int) -> bytes | None:
    count = slot_count(buf)
    if slot < 0 or slot >= count:
        return None
    off, length = _slot(buf, slot)
    if length == 0:
        return None
    return bytes(buf[off : off + length])


def heap_delete(buf: bytearray, slot: int) -> bool:
    count = slot_count(buf)
    if slot < 0 or slot >= count:
        return False
    off, length = _slot(buf, slot)
    if length == 0:
        return False
    _set_slot(buf, slot, 0, 0)
    return True


def heap_scan(buf: bytes | bytearray) -> Iterator[tuple[int, bytes]]:
    for i in range(slot_count(buf)):
        off, length = _slot(buf, i)
        if length:
            yield i, bytes(buf[off : off + length])


class HeapFile:
    """A chain of heap pages holding the rows of one table.

    ``store`` is anything with ``read_page``/``write_page``/``allocate_page``
    (a :class:`~quarry.storage.txn.Transaction` at runtime, a pager in tests).
    """

    def __init__(self, store, first_page: int, last_page: int | None = None) -> None:
        self.store = store
        self.first_page = first_page
        self.last_page = last_page if last_page else first_page

    @staticmethod
    def create(store) -> tuple[int, int]:
        """Allocate the first page of a new heap file; returns ``(first, last)``."""
        page = store.allocate_page()
        buf = bytearray(PAGE_SIZE)
        init_heap_page(buf)
        store.write_page(page, buf)
        return page, page

    def _load(self, page_no: int) -> bytearray:
        buf = bytearray(self.store.read_page(page_no))
        if not is_heap_page(buf):
            raise StorageError(f"page {page_no} is not a heap page")
        return buf

    def insert(self, data: bytes) -> RID:
        if len(data) > PAGE_SIZE - HEADER_SIZE - 4:
            raise StorageError(f"row of {len(data)} bytes does not fit in a page")
        buf = self._load(self.last_page)
        slot = heap_insert(buf, data)
        if slot is not None:
            self.store.write_page(self.last_page, buf)
            return self.last_page, slot
        new_page = self.store.allocate_page()
        nbuf = bytearray(PAGE_SIZE)
        init_heap_page(nbuf)
        slot = heap_insert(nbuf, data)
        if slot is None:  # pragma: no cover - guarded above
            raise StorageError("row does not fit in an empty page")
        set_heap_next(buf, new_page)
        self.store.write_page(self.last_page, buf)
        self.store.write_page(new_page, nbuf)
        self.last_page = new_page
        return new_page, slot

    def get(self, rid: RID) -> bytes | None:
        page, slot = rid
        if page < 2 or page >= self.store.page_count:
            return None
        buf = self.store.read_page(page)
        if not is_heap_page(buf):
            return None
        return heap_get(buf, slot)

    def delete(self, rid: RID) -> bool:
        page, slot = rid
        buf = self._load(page)
        if not heap_delete(buf, slot):
            return False
        self.store.write_page(page, buf)
        return True

    def update(self, rid: RID, data: bytes) -> RID | None:
        """Delete ``rid`` and insert ``data``; returns the new RID (or None if ``rid`` was gone)."""
        if not self.delete(rid):
            return None
        return self.insert(data)

    def scan(self) -> Iterator[tuple[RID, bytes]]:
        page = self.first_page
        seen = 0
        limit = self.store.page_count + 1
        while page and page >= 2 and seen < limit:
            buf = self._load(page)
            for slot, data in heap_scan(buf):
                yield (page, slot), data
            page = heap_next(buf)
            seen += 1
