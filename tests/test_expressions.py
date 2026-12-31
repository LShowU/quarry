import unittest

from quarry.database import Database
from quarry.errors import BinderError, ExecutionError


class ExprBase(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")

    def tearDown(self):
        self.db.close()

    def v(self, expr):
        rows = self.db.execute(f"SELECT {expr}").rows
        return rows[0][0]

    def rows(self, sql):
        return self.db.execute(sql).rows


class ArithmeticTests(ExprBase):
    def test_integer_and_float_arithmetic(self):
        self.assertEqual(self.v("1 + 2 * 3"), 7)
        self.assertEqual(self.v("(1 + 2) * 3"), 9)
        self.assertEqual(self.v("10 - 4 - 3"), 3)
        self.assertEqual(self.v("-5 + 2"), -3)
        self.assertEqual(self.v("7 / 2"), 3.5)
        self.assertEqual(self.v("6 / 2"), 3.0)
        self.assertIsInstance(self.v("6 / 2"), float)
        self.assertEqual(self.v("7 % 3"), 1)
        self.assertEqual(self.v("2.5 * 4"), 10.0)
        self.assertEqual(self.v("1 + 2.5"), 3.5)

    def test_null_propagation(self):
        for expr in ("1 + NULL", "NULL * 2", "-NULL", "NULL / 2", "NULL % 2"):
            self.assertIsNone(self.v(expr), expr)

    def test_division_by_zero(self):
        with self.assertRaises(ExecutionError):
            self.v("1 / 0")
        with self.assertRaises(ExecutionError):
            self.v("1 % 0")
        with self.assertRaises(ExecutionError):
            self.v("1.0 / 0")

    def test_type_errors(self):
        with self.assertRaises(ExecutionError):
            self.v("'a' + 1")
        with self.assertRaises(ExecutionError):
            self.v("-'a'")
        with self.assertRaises(ExecutionError):
            self.v("'a' > 1")
        with self.assertRaises(ExecutionError):
            self.v("'a' * 'b'")

    def test_comparisons_across_numeric_types(self):
        self.assertIs(self.v("1 = 1.0"), True)
        self.assertIs(self.v("2 > 1.5"), True)
        self.assertIs(self.v("TRUE = 1"), True)
        self.assertIs(self.v("FALSE = 0"), True)
        self.assertIs(self.v("'abc' < 'abd'"), True)
        self.assertIs(self.v("'abc' = 'abc'"), True)

    def test_comparison_with_null_is_unknown(self):
        for expr in ("1 = NULL", "1 != NULL", "NULL < 5", "NULL LIKE 'a'", "NULL IN (1, 2)", "NULL BETWEEN 1 AND 2"):
            self.assertIsNone(self.v(expr), expr)

    def test_int64_bounds(self):
        self.assertEqual(self.v("9223372036854775807"), 2**63 - 1)
        self.assertEqual(self.v("-9223372036854775808"), -(2**63))


class LogicTests(ExprBase):
    def test_three_valued_logic(self):
        self.assertIs(self.v("TRUE AND TRUE"), True)
        self.assertIs(self.v("TRUE AND FALSE"), False)
        self.assertIs(self.v("FALSE AND NULL"), False)
        self.assertIs(self.v("TRUE AND NULL"), None)
        self.assertIs(self.v("TRUE OR NULL"), True)
        self.assertIs(self.v("FALSE OR NULL"), None)
        self.assertIs(self.v("NOT FALSE"), True)
        self.assertIs(self.v("NOT NULL"), None)

    def test_truthiness_of_numbers(self):
        self.assertIs(self.v("1 = 1 AND 2"), True)
        # WHERE with a numeric condition
        self.assertEqual(self.rows("SELECT 1 WHERE 0"), [])
        self.assertEqual(self.rows("SELECT 1 WHERE 1"), [(1,)])

    def test_non_boolean_condition_rejected(self):
        with self.assertRaises(ExecutionError):
            self.rows("SELECT 1 WHERE 'yes'")


class StringFunctionTests(ExprBase):
    def test_case_and_length(self):
        self.assertEqual(self.v("LOWER('AbC')"), "abc")
        self.assertEqual(self.v("UPPER('abc')"), "ABC")
        self.assertEqual(self.v("LENGTH('hello')"), 5)
        self.assertEqual(self.v("LENGTH('')"), 0)
        self.assertIsNone(self.v("LOWER(NULL)"))

    def test_trim_family(self):
        self.assertEqual(self.v("TRIM('  x  ')"), "x")
        self.assertEqual(self.v("LTRIM('  x  ')"), "x  ")
        self.assertEqual(self.v("RTRIM('  x  ')"), "  x")

    def test_substr(self):
        self.assertEqual(self.v("SUBSTR('abcdef', 2, 3)"), "bcd")
        self.assertEqual(self.v("SUBSTR('abcdef', 2)"), "bcdef")
        self.assertEqual(self.v("SUBSTR('abcdef', -2)"), "ef")
        self.assertEqual(self.v("SUBSTR('abcdef', 1, 0)"), "")
        self.assertEqual(self.v("SUBSTRING('abcdef', 3)"), "cdef")
        self.assertIsNone(self.v("SUBSTR(NULL, 1)"))

    def test_concat(self):
        self.assertEqual(self.v("CONCAT('a', 'b', 'c')"), "abc")
        self.assertEqual(self.v("CONCAT('a', NULL, 'c')"), "ac")

    def test_like_special_characters(self):
        self.assertIs(self.v("'a.b' LIKE 'a.b'"), True)
        self.assertIs(self.v("'axb' LIKE 'a.b'"), False)  # '.' is literal, not a regex dot
        self.assertIs(self.v("'a%b' LIKE 'a%b'"), True)
        self.assertIs(self.v("'a_b' LIKE 'a\\_b'"), False)  # no ESCAPE support: backslash is literal
        self.assertIs(self.v("'A' LIKE 'a'"), True)

    def test_string_function_type_errors(self):
        with self.assertRaises(ExecutionError):
            self.v("LOWER(5)")
        with self.assertRaises(ExecutionError):
            self.v("SUBSTR(5, 1)")
        with self.assertRaises(ExecutionError):
            self.v("'x' LIKE 5")


class NumericFunctionTests(ExprBase):
    def test_abs_and_round(self):
        self.assertEqual(self.v("ABS(-3)"), 3)
        self.assertEqual(self.v("ABS(-2.5)"), 2.5)
        self.assertEqual(self.v("ROUND(2.4)"), 2.0)
        self.assertEqual(self.v("ROUND(2.5)"), 3.0)
        self.assertEqual(self.v("ROUND(-2.5)"), -3.0)
        self.assertEqual(self.v("ROUND(3.14159, 2)"), 3.14)
        self.assertIsNone(self.v("ABS(NULL)"))

    def test_mod(self):
        self.assertEqual(self.v("MOD(7, 3)"), 1)
        with self.assertRaises(ExecutionError):
            self.v("MOD(1, 0)")

    def test_abs_type_error(self):
        with self.assertRaises(ExecutionError):
            self.v("ABS('x')")


class NullFunctionTests(ExprBase):
    def test_coalesce(self):
        self.assertEqual(self.v("COALESCE(NULL, NULL, 3, 4)"), 3)
        self.assertIsNone(self.v("COALESCE(NULL, NULL)"))
        self.assertEqual(self.v("COALESCE(NULL, 2)"), 2)

    def test_ifnull(self):
        self.assertEqual(self.v("IFNULL(NULL, 5)"), 5)
        self.assertEqual(self.v("IFNULL(1, 5)"), 1)

    def test_nullif(self):
        self.assertIsNone(self.v("NULLIF(1, 1)"))
        self.assertEqual(self.v("NULLIF(1, 2)"), 1)
        self.assertIsNone(self.v("NULLIF(NULL, 1)"))
        self.assertEqual(self.v("NULLIF(1, NULL)"), 1)

    def test_type_of(self):
        self.assertEqual(self.v("TYPEOF(1)"), "INT")
        self.assertEqual(self.v("TYPEOF(1.5)"), "REAL")
        self.assertEqual(self.v("TYPEOF('x')"), "TEXT")
        self.assertEqual(self.v("TYPEOF(TRUE)"), "BOOL")
        self.assertEqual(self.v("TYPEOF(NULL)"), "NULL")

    def test_wrong_argument_counts(self):
        with self.assertRaises(ExecutionError):
            self.v("COALESCE()")
        with self.assertRaises(ExecutionError):
            self.v("IFNULL(1)")
        with self.assertRaises(ExecutionError):
            self.v("ABS(1, 2)")
        with self.assertRaises(ExecutionError):
            self.v("ROUND(1, 2, 3)")
        with self.assertRaises(ExecutionError):
            self.v("SUBSTR('a')")
        self.assertEqual(self.v("CONCAT()"), "")


class CaseAndPredicateTests(ExprBase):
    def test_searched_case(self):
        self.assertEqual(self.v("CASE WHEN 1 = 2 THEN 'a' WHEN 2 = 2 THEN 'b' ELSE 'c' END"), "b")
        self.assertEqual(self.v("CASE WHEN 1 = 2 THEN 'a' END"), None)
        self.assertEqual(self.v("CASE WHEN NULL THEN 'a' WHEN TRUE THEN 'b' END"), "b")

    def test_simple_case_with_null_operand(self):
        # NULL = NULL is unknown, so the WHEN branch is not taken
        self.assertEqual(self.v("CASE NULL WHEN NULL THEN 'a' ELSE 'z' END"), "z")
        self.assertEqual(self.v("CASE 2 WHEN 1 THEN 'one' WHEN 2 THEN 'two' END"), "two")

    def test_in_list_semantics(self):
        self.assertIs(self.v("1 IN (1, 2)"), True)
        self.assertIs(self.v("3 IN (1, 2)"), False)
        self.assertIs(self.v("3 IN (1, NULL)"), None)
        self.assertIs(self.v("1 IN (1, NULL)"), True)
        self.assertIs(self.v("3 NOT IN (1, NULL)"), None)
        self.assertIs(self.v("3 NOT IN (1, 2)"), True)
        self.assertIs(self.v("NULL IN (1, 2)"), None)

    def test_between_semantics(self):
        self.assertIs(self.v("5 BETWEEN 1 AND 10"), True)
        self.assertIs(self.v("5 BETWEEN 10 AND 1"), False)
        self.assertIs(self.v("5 NOT BETWEEN 1 AND 10"), False)
        self.assertIsNone(self.v("5 BETWEEN NULL AND 10"))
        self.assertIsNone(self.v("NULL BETWEEN 1 AND 10"))

    def test_is_null_variants(self):
        self.assertIs(self.v("NULL IS NULL"), True)
        self.assertIs(self.v("1 IS NOT NULL"), True)
        self.assertIs(self.v("1 IS NULL"), False)

    def test_aggregate_function_outside_aggregate_context(self):
        # aggregate over no FROM clause is a valid single-row aggregate query
        self.assertEqual(self.v("SUM(1)"), 1)
        with self.assertRaises(BinderError):
            self.db.execute("SELECT * FROM (SELECT 1 AS x) s WHERE x = COUNT(*)")
        with self.assertRaises(BinderError):
            self.v("SUM(SUM(1))")


if __name__ == "__main__":
    unittest.main()
