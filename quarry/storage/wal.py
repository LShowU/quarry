"""Write-ahead log with redo recovery.

The database uses a no-steal / force policy: a transaction's modified pages
live only in its private shadow until COMMIT.  At commit time the pages are

1. appended to ``wal.log`` together with a commit record and fsynced,
2. written into the data file and fsynced,
3. the log is truncated.

If the process dies between 1 and 3 the log still holds a complete committed
transaction and :func:`recover_wal` replays it onto the data file.  Incomplete
transactions (no commit record) are ignored - their pages never reached the
data file.

Record format (little-endian)::

    record := length:u32 | payload[length]
    payload:= txid:u64 | kind:u8 | (kind == PAGE: page_no:u32 | data[4096])
                                 (kind == COMMIT: nothing)
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

from ..errors import StorageError
from .pager import PAGE_SIZE, Pager

KIND_PAGE = 1
KIND_COMMIT = 2
WAL_NAME = "wal.log"

_REC = struct.Struct("<QBI")


def wal_path_for(db_path: str | os.PathLike[str]) -> Path:
    """The WAL lives next to the database file: ``<db file>.wal``."""
    return Path(str(db_path) + ".wal")


def append_commit(wal_file: Path, txid: int, pages: dict[int, bytes]) -> None:
    """Write all page images of ``txid`` plus a commit record, then fsync."""
    with open(wal_file, "ab") as handle:
        for page_no in sorted(pages):
            data = pages[page_no]
            if len(data) != PAGE_SIZE:
                raise StorageError("cannot log a page of the wrong size")
            payload = _REC.pack(txid, KIND_PAGE, page_no) + data
            handle.write(struct.pack("<I", len(payload)))
            handle.write(payload)
        payload = _REC.pack(txid, KIND_COMMIT, 0)
        handle.write(struct.pack("<I", len(payload)))
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def read_wal(wal_file: Path) -> list[tuple[int, int, int, bytes | None]]:
    """Return ``(txid, kind, page_no, data)`` tuples; a torn tail is ignored."""
    if not wal_file.exists():
        return []
    records: list[tuple[int, int, int, bytes | None]] = []
    with open(wal_file, "rb") as handle:
        blob = handle.read()
    pos = 0
    end = len(blob)
    while pos + 4 <= end:
        (length,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        if length < _REC.size or pos + length > end:
            break
        txid, kind, page_no = _REC.unpack_from(blob, pos)
        rest = blob[pos + _REC.size : pos + length]
        if kind == KIND_PAGE:
            if len(rest) != PAGE_SIZE:
                break
            records.append((txid, KIND_PAGE, page_no, rest))
        elif kind == KIND_COMMIT:
            records.append((txid, KIND_COMMIT, 0, None))
        else:
            break
        pos += length
    return records


def recover_wal(pager: Pager, wal_file: Path) -> int:
    """Replay committed transactions from the WAL into ``pager``.

    Returns the number of transactions replayed.  The WAL is truncated after
    a successful recovery.
    """
    records = read_wal(wal_file)
    if not records:
        if wal_file.exists():
            # torn log with nothing usable: drop it
            os.truncate(wal_file, 0)
        return 0
    committed = {txid for txid, kind, _, _ in records if kind == KIND_COMMIT}
    # pages of committed transactions are applied in log order; later images win
    pages: dict[int, bytes] = {}
    txids: list[int] = []
    for txid, kind, page_no, data in records:
        if kind == KIND_PAGE and data is not None and txid in committed:
            pages[page_no] = data
            if txid not in txids:
                txids.append(txid)
    for page_no in sorted(pages):
        pager.write_page(page_no, pages[page_no])
    pager.flush()
    os.truncate(wal_file, 0)
    return len(txids)
