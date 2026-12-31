"""Transactions: private shadow pages, commit through the WAL, rollback."""

from __future__ import annotations

import itertools
from pathlib import Path

from ..errors import StorageError
from .pager import PAGE_SIZE, Pager
from .wal import append_commit, wal_path_for


class Transaction:
    """A set of page changes that becomes visible atomically on commit.

    Reads fall through to the committed pager when the page was not modified
    in this transaction.  Writes go to a private shadow copy; nothing reaches
    the data file before :meth:`commit`.
    """

    _ids = itertools.count(1)

    def __init__(self, pager: Pager, wal_file: Path | None = None, txid: int | None = None) -> None:
        self.pager = pager
        self.wal_file = wal_file
        self.txid = next(Transaction._ids) if txid is None else txid
        self._shadow: dict[int, bytearray] = {}
        self._new_pages: list[int] = []
        self._base_count = pager.page_count
        self.closed = False

    # ------------------------------------------------------------- page store
    @property
    def page_count(self) -> int:
        return self._base_count + len(self._new_pages)

    def read_page(self, page_no: int) -> bytes:
        if page_no in self._shadow:
            return bytes(self._shadow[page_no])
        if page_no >= self._base_count:
            raise StorageError(f"page {page_no} does not exist")
        return self.pager.read_page(page_no)

    def write_page(self, page_no: int, data: bytes | bytearray) -> None:
        if len(data) != PAGE_SIZE:
            raise StorageError(f"page {page_no} has {len(data)} bytes, expected {PAGE_SIZE}")
        if page_no < 0 or page_no >= self.page_count:
            raise StorageError(f"page {page_no} does not exist")
        self._shadow[page_no] = bytearray(data)

    def allocate_page(self) -> int:
        page_no = self.page_count
        self._new_pages.append(page_no)
        self._shadow[page_no] = bytearray(PAGE_SIZE)
        return page_no

    @property
    def dirty(self) -> bool:
        return bool(self._shadow)

    # ------------------------------------------------------------- lifecycle
    def commit(self) -> None:
        """Persist shadow pages: WAL first (fsync), then data file, then clear the log."""
        if self.closed:
            raise StorageError("transaction already finished")
        if self._shadow:
            pages = {no: bytes(buf) for no, buf in self._shadow.items()}
            if self.pager.path is not None:
                wal = self.wal_file or wal_path_for(self.pager.path)
                append_commit(wal, self.txid, pages)
            for no in sorted(pages):
                self.pager.write_page(no, pages[no])
            self.pager.flush()
            if self.pager.path is not None:
                wal = self.wal_file or wal_path_for(self.pager.path)
                if wal.exists():
                    wal.write_bytes(b"")
        self._shadow.clear()
        self.closed = True

    def rollback(self) -> None:
        self._shadow.clear()
        self._new_pages.clear()
        self.closed = True

    # ---------------------------------------------------------------- helpers
    def changed_pages(self) -> dict[int, bytes]:
        return {no: bytes(buf) for no, buf in self._shadow.items()}

    def savepoint(self) -> tuple[dict[int, bytearray], list[int]]:
        """Snapshot the shadow state so a failed statement can be undone."""
        return ({no: bytearray(buf) for no, buf in self._shadow.items()}, list(self._new_pages))

    def restore(self, snapshot: tuple[dict[int, bytearray], list[int]]) -> None:
        pages, new_pages = snapshot
        self._shadow = {no: bytearray(buf) for no, buf in pages.items()}
        self._new_pages = list(new_pages)
