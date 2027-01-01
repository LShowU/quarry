"""Value types, type coercion and the binary row encoding.

Rows are stored as::

    +------------------+----------------------------------------------+
    | null bitmap      | non-null column payloads, in column order    |
    | ceil(ncols / 8)  | INT: 8B signed, REAL: 8B double,             |
    |                  | TEXT: u16 length + UTF-8, BOOL: 1B           |
    +------------------+----------------------------------------------+

The bitmap uses little-endian bit order: column ``i`` is null when bit
``i % 8`` of byte ``i // 8`` is set.
"""

from __future__ import annotations

import struct

from .errors import TypeMismatch

INT = "INT"
REAL = "REAL"
TEXT = "TEXT"
BOOL = "BOOL"

TYPES = (INT, REAL, TEXT, BOOL)

_TYPE_ALIASES = {
    "INT": INT,
    "INTEGER": INT,
    "BIGINT": INT,
    "SMALLINT": INT,
    "REAL": REAL,
    "FLOAT": REAL,
    "DOUBLE": REAL,
    "NUMERIC": REAL,
    "TEXT": TEXT,
    "VARCHAR": TEXT,
    "CHAR": TEXT,
    "STRING": TEXT,
    "BOOL": BOOL,
    "BOOLEAN": BOOL,
}

INT_MIN = -(2**63)
INT_MAX = 2**63 - 1


def normalise_type(name: str) -> str:
    """Map a SQL type name (``INTEGER``, ``VARCHAR`` ...) to a storage type."""
    try:
        return _TYPE_ALIASES[name.strip().upper()]
    except KeyError:
        raise TypeMismatch(f"unknown type: {name}") from None


def coerce(value: object, typ: str, column: str | None = None) -> object:
    """Convert a Python value to the storage representation of ``typ``.

    ``None`` is always allowed here; NOT NULL enforcement happens in the
    executor.  Conversions that would be lossy (a REAL into an INT column, a
    number into a TEXT column, ...) raise :class:`TypeMismatch`.
    """
    if value is None:
        return None
    where = f" for column {column!r}" if column else ""
    if typ == INT:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            if not (INT_MIN <= value <= INT_MAX):
                raise TypeMismatch(f"integer out of range{where}: {value}")
            return value
        raise TypeMismatch(f"expected INT{where}, got {_kind(value)} {value!r}")
    if typ == REAL:
        if isinstance(value, bool):
            return float(value)
        if isinstance(value, (int, float)):
            return float(value)
        raise TypeMismatch(f"expected REAL{where}, got {_kind(value)} {value!r}")
    if typ == TEXT:
        if isinstance(value, str):
            if len(value.encode("utf-8")) > 0xFFFF:
                raise TypeMismatch(f"text value too long{where} (max 65535 bytes)")
            return value
        raise TypeMismatch(f"expected TEXT{where}, got {_kind(value)} {value!r}")
    if typ == BOOL:
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise TypeMismatch(f"expected BOOL{where}, got {_kind(value)} {value!r}")
    raise TypeMismatch(f"unknown type: {typ}")


def _kind(value: object) -> str:
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT"
    if isinstance(value, float):
        return "REAL"
    if isinstance(value, str):
        return "TEXT"
    return type(value).__name__.upper()


def type_of(value: object) -> str | None:
    if value is None:
        return None
    return _kind(value)


def encode_row(values: list[object] | tuple[object, ...], types: list[str] | tuple[str, ...]) -> bytes:
    """Encode one row into the compact binary tuple format."""
    n = len(types)
    bitmap = bytearray((n + 7) // 8)
    out = bytearray()
    for i, (value, typ) in enumerate(zip(values, types)):
        if value is None:
            bitmap[i >> 3] |= 1 << (i & 7)
            continue
        if typ == INT:
            out += struct.pack("<q", int(value))  # type: ignore[arg-type]
        elif typ == REAL:
            out += struct.pack("<d", float(value))  # type: ignore[arg-type]
        elif typ == TEXT:
            raw = str(value).encode("utf-8")
            if len(raw) > 0xFFFF:
                raise TypeMismatch("text value too long (max 65535 bytes)")
            out += struct.pack("<H", len(raw)) + raw
        elif typ == BOOL:
            out += b"\x01" if value else b"\x00"
        else:
            raise TypeMismatch(f"unknown type: {typ}")
    return bytes(bitmap) + bytes(out)


def decode_row(data: bytes | bytearray | memoryview, types: list[str] | tuple[str, ...]) -> tuple[object, ...]:
    """Decode a binary tuple back into Python values."""
    buf = bytes(data) if not isinstance(data, bytes) else data
    n = len(types)
    bm_len = (n + 7) // 8
    if len(buf) < bm_len:
        raise TypeMismatch("corrupt row: shorter than null bitmap")
    bitmap = buf[:bm_len]
    pos = bm_len
    values: list[object] = []
    for i, typ in enumerate(types):
        if bitmap[i >> 3] & (1 << (i & 7)):
            values.append(None)
            continue
        if typ == INT:
            values.append(struct.unpack_from("<q", buf, pos)[0])
            pos += 8
        elif typ == REAL:
            values.append(struct.unpack_from("<d", buf, pos)[0])
            pos += 8
        elif typ == TEXT:
            length = struct.unpack_from("<H", buf, pos)[0]
            pos += 2
            values.append(buf[pos : pos + length].decode("utf-8"))
            pos += length
        elif typ == BOOL:
            values.append(buf[pos] != 0)
            pos += 1
        else:
            raise TypeMismatch(f"unknown type: {typ}")
    return tuple(values)


def format_value(value: object) -> str:
    """Human-readable rendering used by the CLI table printer."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e15:
            return f"{value:.1f}"
        return repr(value)
    return str(value)


# ------------------------------------------------------------ index key encoding
#: Type tags used by the index key encoding.  A tag is a single byte, so the
#: tags themselves decide how values of different types compare against each
#: other: NULL first, then INT, REAL, TEXT and BOOL.
_TAG_NULL = 0x00
_TAG_INT = 0x01
_TAG_REAL = 0x02
_TAG_TEXT = 0x03
_TAG_BOOL = 0x04


def encode_key_value(value: object, typ: str) -> bytes:
    """Encode one value so that byte order equals SQL order.

    NULL sorts before every other value (as in SQLite), INT and BOOL compare
    numerically, REAL compares numerically with the sign bit flipped for
    negatives, and TEXT compares by code point.  Every encoding is
    self-delimiting, so a composite key is just the concatenation of its parts.
    """
    if value is None:
        return bytes([_TAG_NULL])
    if typ == INT:
        return bytes([_TAG_INT]) + struct.pack(">Q", int(value) + 2**63)  # type: ignore[arg-type]
    if typ == REAL:
        bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]  # type: ignore[arg-type]
        bits ^= 0xFFFFFFFFFFFFFFFF if bits & (1 << 63) else 1 << 63
        return bytes([_TAG_REAL]) + struct.pack(">Q", bits)
    if typ == BOOL:
        return bytes([_TAG_BOOL, 1 if value else 0])
    if typ == TEXT:
        out = bytearray([_TAG_TEXT])
        for byte in str(value).encode("utf-8"):
            out += b"\x00\xff" if byte == 0 else bytes([byte])
        out += b"\x00\x00"  # terminator: shorter prefixes sort first
        return bytes(out)
    raise TypeMismatch(f"unknown type: {typ}")


def encode_key(values: list[object] | tuple[object, ...], types: list[str] | tuple[str, ...]) -> bytes:
    """Encode a tuple of column values into one composite B+ tree key."""
    if len(values) != len(types):
        raise TypeMismatch(f"index key has {len(values)} value(s) for {len(types)} type(s)")
    return b"".join(encode_key_value(value, typ) for value, typ in zip(values, types))
