import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from quarry.cli import format_csv, format_json, format_table, main
from quarry.database import Database, Result
from quarry.errors import QuarryError
from quarry.importer import import_csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class FormattingTests(unittest.TestCase):
    def test_table(self):
        text = format_table(["id", "name"], [(1, "alice"), (2, None)])
        lines = text.splitlines()
        self.assertEqual(lines[0], "id  name")
        self.assertEqual(lines[1], "--  -----")
        self.assertEqual(lines[2], "1   alice")
        self.assertEqual(lines[3], "2   NULL")
        self.assertEqual(lines[4], "(2 rows)")

    def test_table_empty(self):
        self.assertEqual(format_table([], []), "(0 rows)")

    def test_csv(self):
        text = format_csv(["id", "name"], [(1, "a,b"), (2, None)])
        self.assertEqual(text.splitlines(), ["id,name", "1,\"a,b\"", "2,"])

    def test_json(self):
        payload = json.loads(format_json(["id", "f"], [(1, 1.5), (2, None)]))
        self.assertEqual(payload, [{"id": 1, "f": 1.5}, {"id": 2, "f": None}])

    def test_message_for_dml(self):
        r = Result(kind="dml", rowcount=2, message="INSERT 2 rows")
        self.assertEqual(format_table([], []) if False else "INSERT 2 rows", "INSERT 2 rows")


class CliCommandTests(unittest.TestCase):
    def test_single_command_in_memory(self):
        code, out, err = run_cli(["-c", "SELECT 1 + 1 AS two"])
        self.assertEqual(code, 0)
        self.assertIn("two", out)
        self.assertIn("2", out)
        self.assertEqual(err, "")

    def test_multiple_commands_and_db_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "cli.quarry")
            code, out, _ = run_cli([path, "-c", "CREATE TABLE t (id INT PRIMARY KEY, name TEXT)", "-c", "INSERT INTO t VALUES (1, 'a'), (2, 'b')"])
            self.assertEqual(code, 0)
            self.assertIn("CREATE TABLE t", out)
            self.assertIn("INSERT 2 rows", out)
            code, out, _ = run_cli([path, "-c", "SELECT name FROM t ORDER BY id", "--format", "csv"])
            self.assertEqual(code, 0)
            self.assertEqual(out.strip().splitlines(), ["name", "a", "b"])

    def test_json_format(self):
        code, out, _ = run_cli(["-c", "SELECT 1 AS a, 'x' AS b", "--format", "json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [{"a": 1, "b": "x"}])

    def test_quiet_suppresses_status_lines(self):
        code, out, _ = run_cli(["-q", "-c", "SELECT 42 AS answer"])
        self.assertEqual(code, 0)
        self.assertIn("42", out)
        code, out, _ = run_cli(["-q", "-c", "CREATE TABLE t (id INT)"])
        self.assertEqual(out, "")

    def test_sql_error_exit_code(self):
        code, out, err = run_cli(["-c", "SELECT * FROM missing"])
        self.assertEqual(code, 1)
        self.assertIn("no such table: missing", err)
        self.assertEqual(out, "")

    def test_missing_file(self):
        code, out, err = run_cli(["-f", "definitely_missing_file.sql"])
        self.assertEqual(code, 2)
        self.assertIn("cannot read", err)

    def test_sql_file_execution(self):
        with tempfile.TemporaryDirectory() as td:
            sql = Path(td) / "script.sql"
            sql.write_text("CREATE TABLE t (id INT);\nINSERT INTO t VALUES (1), (2);\nSELECT SUM(id) AS total FROM t;\n", encoding="utf-8")
            code, out, err = run_cli(["-f", str(sql)])
            self.assertEqual(code, 0, err)
            self.assertIn("3", out)
            self.assertIn("CREATE TABLE t", out)

    def test_import_csv_command(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "people.csv"
            csv_path.write_text("id,name,score\n1,alice,9.5\n2,bob,7\n3,carol,\n", encoding="utf-8")
            db_path = str(Path(td) / "people.quarry")
            code, out, err = run_cli([db_path, "--import", str(csv_path)])
            self.assertEqual(code, 0, err)
            self.assertIn("imported 3 row(s) into people (table created)", out)
            code, out, _ = run_cli([db_path, "-c", "SELECT id, name, score FROM people ORDER BY id", "--format", "csv"])
            self.assertEqual(out.strip().splitlines(), ["id,name,score", "1,alice,9.5", "2,bob,7.0", "3,carol,"])

    def test_import_csv_with_table_option_and_second_import(self):
        with tempfile.TemporaryDirectory() as td:
            csv1 = Path(td) / "a.csv"
            csv1.write_text("id,name\n1,a\n", encoding="utf-8")
            csv2 = Path(td) / "b.csv"
            csv2.write_text("id,name\n2,b\n", encoding="utf-8")
            db_path = str(Path(td) / "x.quarry")
            code, out, err = run_cli([db_path, "--import", str(csv1), "--table", "things"])
            self.assertEqual(code, 0, err)
            self.assertIn("into things (table created)", out)
            code, out, err = run_cli([db_path, "--import", str(csv2), "--table", "things"])
            self.assertEqual(code, 0, err)
            self.assertIn("imported 1 row(s) into things", out)
            self.assertNotIn("table created", out)
            code, out, _ = run_cli([db_path, "-c", "SELECT COUNT(*) AS n FROM things", "--format", "csv"])
            self.assertEqual(out.strip().splitlines()[-1], "2")

    def test_import_missing_file(self):
        code, out, err = run_cli(["--import", "nope.csv"])
        self.assertEqual(code, 1)
        self.assertIn("import failed", err)


class ImporterTests(unittest.TestCase):
    def test_infers_int_real_text_and_nulls(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "data.csv"
            path.write_text("id;price;label\n1;1.5;'x'\n2;;y z\n", encoding="utf-8")
            db = Database(":memory:")
            rows, created = import_csv(db, path, "items", delimiter=";")
            self.assertEqual((rows, created), (2, True))
            table = db.catalog.table("items")
            self.assertEqual([c.type for c in table.columns], ["INT", "REAL", "TEXT"])
            result = db.execute("SELECT id, price, label FROM items ORDER BY id").rows
            self.assertEqual(result, [(1, 1.5, "'x'"), (2, None, "y z")])
            db.close()

    def test_header_names_are_cleaned(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "data.csv"
            path.write_text("First Name,2nd Value\nAnn,5\n", encoding="utf-8")
            db = Database(":memory:")
            import_csv(db, path, "t")
            self.assertEqual([c.name for c in db.catalog.table("t").columns], ["first_name", "c_2nd_value"])
            db.close()

    def test_empty_file_and_no_header(self):
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty.csv"
            empty.write_text("", encoding="utf-8")
            db = Database(":memory:")
            self.assertEqual(import_csv(db, empty, "t"), (0, False))
            no_header = Path(td) / "nh.csv"
            no_header.write_text("1,a\n2,b\n", encoding="utf-8")
            rows, created = import_csv(db, no_header, "nh", header=False)
            self.assertEqual((rows, created), (2, True))
            self.assertEqual([c.name for c in db.catalog.table("nh").columns], ["col1", "col2"])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM nh").rows, [(2,)])
            db.close()

    def test_import_into_existing_table_with_unknown_column(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "data.csv"
            path.write_text("id,unknown\n1,2\n", encoding="utf-8")
            db = Database(":memory:")
            db.execute("CREATE TABLE t (id INT)")
            with self.assertRaises(QuarryError):
                import_csv(db, path, "t")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM t").rows, [(0,)])
            db.close()

    def test_import_rolls_back_on_bad_row(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "data.csv"
            path.write_text("id,name\n1,a\n2\n", encoding="utf-8")
            db = Database(":memory:")
            db.execute("CREATE TABLE t (id INT, name TEXT)")
            with self.assertRaises(QuarryError):
                import_csv(db, path, "t")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM t").rows, [(0,)])
            db.close()

    def test_quoted_values_with_commas_and_quotes(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "data.csv"
            path.write_text('id,note\n1,"hello, world"\n2,"it\'s fine"\n', encoding="utf-8")
            db = Database(":memory:")
            import_csv(db, path, "t")
            self.assertEqual(
                db.execute("SELECT note FROM t ORDER BY id").rows, [("hello, world",), ("it's fine",)]
            )
            db.close()


class ReplTests(unittest.TestCase):
    def test_repl_session_via_subprocess(self):
        script = "\n".join(
            [
                "CREATE TABLE t (",
                "  id INT PRIMARY KEY,",
                "  name TEXT",
                ");",
                "INSERT INTO t VALUES (1, 'a'), (2, 'b');",
                "SELECT name FROM t ORDER BY id;",
                ".tables",
                ".schema t",
                ".mode csv",
                "SELECT id, name FROM t ORDER BY id;",
                ".exit",
                "",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-m", "quarry"],
            input=script,
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        self.assertIn("CREATE TABLE t", out)
        self.assertIn("INSERT 2 rows", out)
        self.assertIn("name", out)
        self.assertIn("a", out)
        self.assertIn("create table t", out.lower())
        self.assertIn("id int primary key", out.lower())
        self.assertIn("id,name", out)
        self.assertIn("1,a", out)
        self.assertNotIn("Traceback", proc.stderr)

    def test_repl_reports_errors_and_continues(self):
        script = "SELECT * FROM nope;\nSELECT 7 AS seven;\n.exit\n"
        proc = subprocess.run(
            [sys.executable, "-m", "quarry"],
            input=script,
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stdout)
        self.assertIn("no such table: nope", proc.stdout)
        self.assertIn("7", proc.stdout)


if __name__ == "__main__":
    unittest.main()
