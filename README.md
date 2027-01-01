# quarry

A relational SQL database engine written from scratch in pure Python — no dependencies,
no SQLite, no parser generators. It has its own lexer, recursive-descent parser, binder,
cost-based-ish optimizer, volcano-style executor, page-oriented storage engine, on-disk
B+ tree indexes and a write-ahead log with crash recovery.

```
SQL text → tokens → AST → bound plan → optimized plan → physical plan → rows
                          ↑                                       ↕
                     catalog  ←────  heap pages · B+ tree · WAL · transactions
```

It is small enough to read end-to-end (about 5,000 lines of library code) and complete
enough to run real analytical and transactional workloads:

- `BEGIN` / `COMMIT` / `ROLLBACK`, per-statement atomicity, multi-statement scripts
- 4 KiB pages, slotted heap pages, persistent B+ tree indexes (int64 keys and composite byte keys) with duplicate keys
- ARIES-flavoured WAL: page images + commit records, redo on reopen, torn-tail tolerant
- `INNER` / `LEFT` / `CROSS` joins, hash joins, correlated subqueries, `IN` / `EXISTS`
- `GROUP BY ... HAVING`, `DISTINCT`, `UNION [ALL]`, `ORDER BY` (aliases, ordinals, hidden columns)
- `WITH` common table expressions (several per statement, each may use the earlier ones)
- `INSERT INTO ... SELECT ...` as well as `INSERT INTO ... VALUES ...`
- `EXPLAIN` and `EXPLAIN ANALYZE` showing the chosen plan and actual row counts
- CSV import with schema and type inference

## Quick start

```console
$ python -m quarry
quarry> CREATE TABLE emp (id INT PRIMARY KEY, name TEXT NOT NULL, dept_id INT, salary INT);
quarry> INSERT INTO emp VALUES (1, 'alice', 1, 120), (2, 'bob', 1, 100), (3, 'carol', 2, 130);
quarry> SELECT dept_id, COUNT(*) AS n, SUM(salary) AS payroll FROM emp GROUP BY dept_id ORDER BY payroll DESC;
dept_id  n  payroll
-------  -  -------
1        2  220
2        1  130
(2 rows)
```

One-shot commands, files and CSV import:

```console
$ python -m quarry hr.db --import examples/employees.csv --table employees
imported 7 row(s) into employees (table created)

$ python -m quarry hr.db -c "SELECT dept_id, COUNT(*) AS n, ROUND(AVG(salary), 1) AS avg_salary FROM employees GROUP BY dept_id ORDER BY dept_id"
dept_id  n  avg_salary
-------  -  ----------
1        3  103.3
2        2  112.5
3        2  75.0
(3 rows)

$ python -m quarry hr.db -c "SELECT id, name, salary FROM employees WHERE salary > 100 ORDER BY salary DESC" --format csv
id,name,salary
3,carol,130
1,alice,120

$ python -m quarry demo.db -f examples/demo.sql --format table    # schema, data, analytics, EXPLAIN
```

Output formats: `table` (default), `csv`, `json`. Exit codes: `0` ok, `1` SQL error, `2` cannot open a file.

## The query pipeline

Every statement goes through the same stages; each stage is a separate module with its
own tests.

1. **Lexer** (`lexer.py`) — hand-written scanner. Unquoted identifiers fold to lower case;
   `"Quoted"` identifiers keep their case; `--` and `/* */` comments; `''` escapes;
   two-character operators (`<=`, `>=`, `<>`, `!=`).
2. **Parser** (`parser.py`) — recursive-descent parser producing the AST in `ast_nodes.py`.
   Errors carry the position and a caret-annotated excerpt. Also answers `is_complete(sql)`,
   which the REPL uses to decide whether to keep reading continuation lines.
3. **Binder** (`planner.py`) — resolves tables and columns against the catalog, enforces
   scoping (local columns shadow outer ones, ambiguous references are errors, correlated
   subqueries become `OuterRef`s), checks types, validates aggregates and `GROUP BY`
   legality, expands `SELECT *`, and rewrites `ORDER BY` aliases / ordinals / hidden sort
   columns.
4. **Optimizer** (`planner.py`) — constant folding, predicate splitting, and predicate
   pushdown through joins, aggregates, sorts, distincts and set operations (with the
   correct rule that right-side predicates of a `LEFT JOIN` must not be pushed down).
5. **Physical planning** — picks index range scans when a predicate constrains an indexed
   integer column (merging multiple bounds on the same column), picks hash joins for
   equi-joins and nested-loop joins otherwise, and estimates cardinalities for `EXPLAIN`.
6. **Executor** (`operators.py`, `expr.py`) — iterator-based volcano operators. Expressions
   implement SQL three-valued logic (`NULL` propagation, `AND`/`OR` with unknown),
   `LIKE`, `BETWEEN`, `IN`, `CASE`, and a set of scalar functions.

### EXPLAIN

```console
$ python -m quarry demo.db -c "EXPLAIN SELECT e.name, e.salary FROM emp e JOIN dept d ON e.dept_id = d.id WHERE e.id BETWEEN 2 AND 5 AND d.budget > 300 ORDER BY e.salary DESC"
plan
------------------------------------------------
Sort  keys=[salary DESC]  [est rows=1]
  Project  exprs=e.name, e.salary  [est rows=1]
    HashJoin  kind=INNER  keys=[e.dept_id] = [d.id]  build=right  [est rows=1]
      IndexScan  table=emp  index=emp_pk  lo=2 (>=)  hi=5 (<=)  [est rows=1]
      Filter  cond=(d.budget > 300)  [est rows=1]
        SeqScan  table=dept  alias=d  [est rows=3]
```

`EXPLAIN ANALYZE <query>` executes the query and annotates every operator with
`[actual rows=N, time=X.XXms]`.

## SQL reference

| Area | Supported |
| --- | --- |
| DDL | `CREATE TABLE [IF NOT EXISTS]`, column `INT` / `REAL` / `TEXT` / `BOOL`, `NOT NULL`, `DEFAULT`, `PRIMARY KEY`, `UNIQUE`, `DROP TABLE [IF EXISTS]`, `CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (col1, col2, ...)` |
| DML | `INSERT INTO ... VALUES (...), (...)` (column list optional), `INSERT INTO t [(cols)] SELECT ...`, `UPDATE ... SET ... [WHERE ...]`, `DELETE FROM ... [WHERE ...]` |
| Queries | `SELECT [DISTINCT]`, `*`, `t.*`, aliases, `FROM` table / derived table / subquery / `WITH` query name, `WITH name AS (query) [, ...] <query>`, `INNER` / `LEFT [OUTER]` / `CROSS JOIN`, `ON`, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY ... ASC/DESC` (multiple keys, aliases, ordinals), `LIMIT`, `OFFSET`, `UNION [ALL]` |
| Predicates | `= <> != < <= > >=`, `AND OR NOT`, `IS [NOT] NULL`, `[NOT] BETWEEN`, `[NOT] IN (list \| subquery)`, `[NOT] LIKE` (`%`, `_`), `[NOT] EXISTS`, scalar subqueries |
| Expressions | `+ - * / %`, unary `-`, `CASE WHEN ... THEN ... ELSE ... END`, `CASE expr WHEN ...` |
| Aggregates | `COUNT(*)`, `COUNT(expr)`, `SUM`, `AVG`, `MIN`, `MAX`, `DISTINCT` inside aggregates |

`CREATE [UNIQUE] INDEX name ON table (col1, col2, ...)` builds a composite index over
one or more columns of any supported type. Index keys are encoded as order-preserving
byte strings (NULL < INT < REAL < TEXT < BOOL), and the planner uses the index for
equality on the leading column, a range on the leading column, equality on all columns,
and an equality prefix followed by a range on the next column; `EXPLAIN` shows the
chosen `IndexScan`. A `UNIQUE` index compares the whole column tuple. Rows with `NULL`
in any indexed column are still stored in the index (so prefix scans see them), but
such rows are never considered duplicates.
| Functions | `COALESCE`, `IFNULL`, `NULLIF`, `LOWER`, `UPPER`, `LENGTH`, `ABS`, `ROUND`, `SUBSTR`/`SUBSTRING`, `TRIM`, `LTRIM`, `RTRIM`, `TYPEOF`, `CONCAT`, `MOD` |
| Transactions | `BEGIN [TRANSACTION]`, `COMMIT`, `ROLLBACK`; autocommit when no transaction is open |
| Introspection | `EXPLAIN`, `EXPLAIN ANALYZE` |

Types are checked strictly: no implicit string↔number coercion, `REAL` does not
silently accept integers, integers are 64-bit signed, `NULL` comparisons yield `NULL`.

Common table expressions and `INSERT ... SELECT`:

```console
quarry> WITH rich AS (SELECT name, salary FROM emp WHERE salary > 100), payroll AS (SELECT SUM(salary) AS total FROM rich) SELECT r.name, p.total FROM rich r CROSS JOIN payroll p ORDER BY r.name;
name   total
-----  -----
alice  250
carol  250
(2 rows)

quarry> INSERT INTO emp (id, name, dept_id, salary) SELECT id + 100, name, dept_id, salary FROM emp;
INSERT 3 rows
```

Each `WITH` query is bound before the next one, so a later query may read an earlier one;
a `WITH` query name hides a table of the same name.

## Storage engine

The storage layer lives in `quarry/storage/` and knows nothing about SQL.

- **Pager** (`pager.py`) — fixed 4 KiB pages over a file or an in-memory buffer. Page 0 is
  the file header (magic `QUARRY01`), page 1 holds the catalog as JSON, pages 2+ hold
  heap pages, B+ tree pages and free pages.
- **Slotted heap pages** (`heap.py`) — 12-byte header (`type`, `slot_count`, `free_end`,
  `next_page`), a slot directory of `(offset, length)` pairs growing from the front, and
  tuples packed from the back. Deleted slots become tombstones that are reused. Rows are
  identified by a 64-bit `RID` (`page << 16 | slot`).
- **B+ tree indexes** (`btree.py`) — persisted on disk, keyed by `(key, rid)` pairs so
  duplicate keys are supported. Leaves are chained for range scans; inserts split full
  nodes upward and grow a new root; deletes are lazy (no rebalancing). Index pages have
  their own page type, so the tree can be reopened and reused.
- **Write-ahead log** (`wal.py`) — a `*.wal` file next to the database. Committing a
  transaction first appends the full page images of every dirty page followed by a commit
  record, fsyncs, then writes the pages into the main file and clears the WAL. On open,
  committed transactions are redone in log order and the WAL is truncated; incomplete
  transactions and torn tail records are ignored. Uncommitted writes never reach the
  main file.
- **Transactions** (`txn.py`) — shadow-page transactions: readers inside a transaction
  see its own writes, `ROLLBACK` discards the shadow pages, `COMMIT` goes through the WAL.
  Statement-level atomicity means a failed statement inside `BEGIN` leaves earlier
  statements intact while reverting its own partial effects (including catalog changes).

## CLI

```
python -m quarry [DATABASE] [options]

  -c, --command SQL     execute SQL (repeatable)
  -f, --file PATH       execute a file of statements
      --format FORMAT   table | csv | json (default: table)
      --import CSV      import a CSV file into --table
      --table NAME      target table for --import
      --no-header       CSV has no header row; columns are named col1, col2, ...
  -q, --quiet           suppress status lines (CREATE TABLE, INSERT n rows, ...)
      --version
```

Without `-c` or `-f` the tool starts a REPL. Dot commands:

| Command | Effect |
| --- | --- |
| `.tables` | list tables |
| `.schema [table]` | show `CREATE TABLE` and index statements |
| `.indexes` | list indexes |
| `.import FILE TABLE` | import a CSV file |
| `.read FILE` | execute a SQL file |
| `.mode table\|csv\|json` | change output format |
| `.timer on\|off` | print statement timing |
| `.help`, `.exit` / `.quit` | |

## CSV import

`python -m quarry db --import data.csv --table name` creates the table if missing,
infers column types (`INT`, `REAL`, `TEXT`) from the data, cleans column names, and
inserts rows in batches inside a transaction. Empty cells become `NULL`.

## Using it as a library

```python
from quarry import Database

with Database("hr.db") as db:
    db.execute("CREATE TABLE emp (id INT PRIMARY KEY, name TEXT, salary INT)")
    db.begin()
    db.execute("INSERT INTO emp VALUES (1, 'alice', 120)")
    db.commit()
    result = db.execute("SELECT name FROM emp WHERE salary > 100")
    print(result.columns, result.rows)   # ['name'] [('alice',)]
```

`Database(":memory:")` is the default. `Database.execute()` returns a `Result` with
`kind`, `columns`, `rows`, `rowcount` and `message`; `db.executescript(sql)` runs
multiple statements. Transactions:

```python
db.begin()
db.execute("INSERT INTO emp VALUES (2, 'bob', 100)")
db.rollback()          # or db.commit()
```

## Limitations

This is an educational engine, not a production database. Known simplifications:

- Single-process, single-writer; no MVCC, locking or isolation levels beyond
  serialized transactions.
- No `ALTER TABLE`, `DROP INDEX`, views, triggers, foreign keys, `RIGHT`/`FULL JOIN` or
  `USING`.
- `WITH` is not recursive (`WITH RECURSIVE` is rejected) and a `WITH` query cannot declare
  a column list (`WITH c (a, b) AS ...`); alias the columns in its `SELECT` instead. A
  `WITH` clause is only accepted at the start of a statement, not inside a subquery.
- `INSERT INTO ... SELECT` materialises the whole source before inserting, so a query that
  reads the target table sees its pre-insert contents.
- Column-level `PRIMARY KEY` and `UNIQUE` are only allowed on `INT` columns; uniqueness
  is enforced through the index and `NULL`s are not considered duplicates. A separate
  `CREATE UNIQUE INDEX` may cover columns of any supported type.
- `TEXT` values are limited to 65,535 bytes; the JSON catalog must fit in a single page
  (about 4 KiB).
- B+ tree deletes do not merge or rebalance nodes; freed space is not reclaimed.
- An index key must fit in a single 4 KiB page (roughly 4 KB after encoding). Very long
  `TEXT` values, or composites whose encoded columns exceed that, are rejected when the
  index is built or maintained. Indexes are not used for `ORDER BY`, joins, `IN` lists or
  predicates on non-leading columns alone.
- No `FLOAT`/`DECIMAL`/`DATE`/`BLOB` types, no outer-join duplicate-key semantics
  beyond what the tests cover, no planner statistics beyond row counts.
- The optimizer does not reorder joins; it only chooses access paths and join algorithms.

## Development

```console
$ python -m unittest discover -s tests -v
```

328 tests cover the lexer, parser, value encoding, storage primitives (pager, heap,
B+ tree, byte-key tree, WAL recovery), DDL/DML, query semantics, composite indexes,
common table expressions, expressions, optimizer rules, transactions and the CLI/REPL.

```
quarry/
  lexer.py parser.py ast_nodes.py     front end
  planner.py                           binder, optimizer, physical plans
  operators.py expr.py                 execution and expression evaluation
  database.py catalog.py values.py     statement execution and catalog
  importer.py cli.py                   CSV import and command line
  storage/pager.py heap.py btree.py    pages, heap files, int64 indexes
  storage/keytree.py                   byte-key B+ tree for composite indexes
  storage/wal.py txn.py                write-ahead log and transactions
  examples/                            demo.sql, employees.csv
  tests/                               unittest suite
```

## License

MIT — see [LICENSE](LICENSE).
