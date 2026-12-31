"""The pager: fixed-size 4 KiB pages backed by a single database file.

Page numbers start at 0.  Pages 0 and 1 are reserved for the database header
and the catalog; user pages start at 2.  A ``Pager(None)`` keeps pages in
memory, which is handy for tests.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..errors import StorageError

PAGE_SIZE = 4096
META_PAGE = 0
CATALOG_PAGE = 1
FIRST_FREE_PAGE = 2
MAGIC = b"QUARRY01"


class Pager:
    """Reads and writes whole pages, either in a file or in memory."""

    def __init__(self, path: str | os.PathLike[str] | None) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self._file = None
        self._mem: list[bytearray] | None = None
        if self.path is None:
            self._mem = []
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "r+b" if self.path.exists() else "w+b")

    # ------------------------------------------------------------------ queries
    @property
    def page_count(self) -> int:
        if self._mem is not None:
            return len(self._mem)
        assert self._file is not None
        return self._file.seek(0, os.SEEK_END) // PAGE_SIZE

    # --------------------------------------------------------------------- I/O
    def read_page(self, page_no: int) -> bytes:
        if page_no < 0:
            raise StorageError(f"invalid page number: {page_no}")
        if self._mem is not None:
            if page_no >= len(self._mem):
                raise StorageError(f"page {page_no} does not exist")
            return bytes(self._mem[page_no])
        assert self._file is not None
        if page_no >= self.page_count:
            raise StorageError(f"page {page_no} does not exist")
        self._file.seek(page_no * PAGE_SIZE)
        data = self._file.read(PAGE_SIZE)
        if len(data) != PAGE_SIZE:
            raise StorageError(f"short read on page {page_no}")
        return data

    def write_page(self, page_no: int, data: bytes | bytearray) -> None:
        if len(data) != PAGE_SIZE:
            raise StorageError(f"page {page_no} has {len(data)} bytes, expected {PAGE_SIZE}")
        if page_no < 0:
            raise StorageError(f"invalid page number: {page_no}")
        if self._mem is not None:
            while len(self._mem) <= page_no:
                self._mem.append(bytearray(PAGE_SIZE))
            self._mem[page_no][:] = data
            return
        assert self._file is not None
        self._file.seek(page_no * PAGE_SIZE)
        self._file.write(data)

    def allocate_page(self) -> int:
        page_no = self.page_count
        self.write_page(page_no, bytes(PAGE_SIZE))
        return page_no

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()
            os.fsync(self._file.fileno())

    def close(self) -> None:
        if self._file is not None:
            self.flush()
            self._file.close()
            self._file = None

    def truncate(self, pages: int) -> None:
        """Shrink the database to ``pages`` pages (used by tests and recovery)."""
        if self._mem is not None:
            del self._mem[pages:]
            return
        assert self._file is not None
        self._file.seek(pages * PAGE_SIZE)
        self._file.truncate()
        self.flush()


def init_database_pages(pager: Pager, catalog_bytes: bytes) -> None:
    """Write the header page and the (empty) catalog page of a brand-new database."""
    header = bytearray(PAGE_SIZE)
    header[0:8] = MAGIC
    header[8:10] = PAGE_SIZE.to_bytes(2, "little")
    header[10:12] = (1).to_bytes(2, "little")  # format version
    pager.write_page(META_PAGE, header)
    write_catalog_page(pager, catalog_bytes)
    pager.flush()


def write_catalog_page(pager: Pager, catalog_bytes: bytes) -> None:
    if len(catalog_bytes) > PAGE_SIZE - 4:
        raise StorageError("catalog does not fit in one page; too many tables/indexes")
    page = bytearray(PAGE_SIZE)
    page[0:4] = len(catalog_bytes).to_bytes(4, "little")
    page[4 : 4 + len(catalog_bytes)] = catalog_bytes
    pager.write_page(CATALOG_PAGE, page)


def read_catalog_page(pager: Pager) -> bytes:
    page = pager.read_page(CATALOG_PAGE)
    length = int.from_bytes(page[0:4], "little")
    if length > PAGE_SIZE - 4:
        raise StorageError("corrupt catalog page")
    return page[4 : 4 + length]


def check_header(pager: Pager) -> None:
    page = pager.read_page(META_PAGE)
    if page[0:8] != MAGIC:
        raise StorageError(f"not a quarry database (bad magic {page[0:8]!r})")
