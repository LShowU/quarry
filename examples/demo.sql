-- quarry demo: schema, data, joins, aggregates, subqueries, CTE-free analytics
CREATE TABLE dept (
  id INT PRIMARY KEY,
  name TEXT NOT NULL,
  budget INT
);
CREATE TABLE emp (
  id INT PRIMARY KEY,
  name TEXT NOT NULL,
  dept_id INT,
  salary INT,
  manager_id INT
);
INSERT INTO dept VALUES (1, 'engineering', 900), (2, 'sales', 400), (3, 'support', 150);
INSERT INTO emp VALUES
  (1, 'alice', 1, 120, 3),
  (2, 'bob',   1, 100, 1),
  (3, 'carol', 2, 130, 4),
  (4, 'dave',  1,  90, 1),
  (5, 'erin',  2,  95, 3),
  (6, 'frank', 3,  80, 6),
  (7, 'grace', 3,  70, 6);

-- per-department payroll, highest paid first
SELECT d.name AS department, COUNT(*) AS headcount, SUM(e.salary) AS payroll, AVG(e.salary) AS average
FROM emp e JOIN dept d ON e.dept_id = d.id
GROUP BY d.name
HAVING COUNT(*) >= 2
ORDER BY payroll DESC;

-- employees earning more than their own department's average
SELECT e.name, e.salary
FROM emp e
WHERE e.salary > (SELECT AVG(x.salary) FROM emp x WHERE x.dept_id = e.dept_id)
ORDER BY e.salary DESC;

-- the query planner turns the equality join into a hash join and the
-- primary-key lookup into an index scan
EXPLAIN SELECT e.name, e.salary
FROM emp e JOIN dept d ON e.dept_id = d.id
WHERE e.id BETWEEN 2 AND 5 AND d.budget > 300
ORDER BY e.salary DESC;
