import unittest

from quarry.errors import TypeMismatch
from quarry.values import (
    BOOL,
    INT,
    REAL,
    TEXT,
    coerce,
    decode_row,
    encode_row,
    format_value,
    normalise_type,
)


class TypeCoercionTests(unittest.TestCase):
    def test_normalise_type_aliases(self):
        self.assertEqual(normalise_type("integer"), INT)
        self.assertEqual(normalise_type("VARCHAR"), TEXT)
        self.assertEqual(normalise_type("DOUBLE"), REAL)
        self.assertEqual(normalise_type("boolean"), BOOL)
        with self.assertRaises(TypeMismatch):
            normalise_type("BLOB")

    def test_coerce_int(self):
        self.assertEqual(coerce(5, INT), 5)
        self.assertEqual(coerce(True, INT), 1)
        self.assertIsNone(coerce(None, INT))
        with self.assertRaises(TypeMismatch):
            coerce(5.5, INT)
        with self.assertRaises(TypeMismatch):
            coerce("5", INT)
        with self.assertRaises(TypeMismatch):
            coerce(2**63, INT)

    def test_coerce_real_accepts_ints(self):
        self.assertEqual(coerce(5, REAL), 5.0)
        self.assertIsInstance(coerce(5, REAL), float)
        with self.assertRaises(TypeMismatch):
            coerce("5.0", REAL)

    def test_coerce_text(self):
        self.assertEqual(coerce("hi", TEXT), "hi")
        with self.assertRaises(TypeMismatch):
            coerce(123, TEXT)

    def test_coerce_bool(self):
        self.assertIs(coerce(1, BOOL), True)
        self.assertIs(coerce(0, BOOL), False)
        with self.assertRaises(TypeMismatch):
            coerce(2, BOOL)

    def test_error_mentions_column(self):
        with self.assertRaises(TypeMismatch) as ctx:
            coerce("x", INT, "age")
        self.assertIn("age", str(ctx.exception))


class RowEncodingTests(unittest.TestCase):
    TYPES = [INT, REAL, TEXT, BOOL]

    def test_roundtrip(self):
        row = [1, 2.5, "héllo", True]
        self.assertEqual(decode_row(encode_row(row, self.TYPES), self.TYPES), tuple(row))

    def test_nulls_roundtrip(self):
        row = [None, None, None, None]
        self.assertEqual(decode_row(encode_row(row, self.TYPES), self.TYPES), (None, None, None, None))
        row = [None, 1.0, None, False]
        self.assertEqual(decode_row(encode_row(row, self.TYPES), self.TYPES), tuple(row))

    def test_empty_and_long_text(self):
        types = [TEXT]
        for s in ["", "a" * 5000, "unicode \u2603 \U0001f600"]:
            self.assertEqual(decode_row(encode_row([s], types), types), (s,))

    def test_negative_int_and_extremes(self):
        types = [INT, INT]
        row = [-(2**63), 2**63 - 1]
        self.assertEqual(decode_row(encode_row(row, types), types), tuple(row))

    def test_float_precision(self):
        types = [REAL]
        row = [3.141592653589793]
        self.assertEqual(decode_row(encode_row(row, types), types), tuple(row))

    def test_null_bitmap_length(self):
        types = [INT] * 9
        data = encode_row([None] * 9, types)
        self.assertEqual(len(data), 2)  # 2 bytes bitmap, no payload
        self.assertEqual(decode_row(data, types), (None,) * 9)


class FormatValueTests(unittest.TestCase):
    def test_formatting(self):
        self.assertEqual(format_value(None), "NULL")
        self.assertEqual(format_value(True), "true")
        self.assertEqual(format_value(False), "false")
        self.assertEqual(format_value(3), "3")
        self.assertEqual(format_value(3.0), "3.0")
        self.assertEqual(format_value(2.5), "2.5")
        self.assertEqual(format_value("x"), "x")


if __name__ == "__main__":
    unittest.main()
