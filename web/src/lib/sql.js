// Running queries in sql.js and comparing results the way
// hinglish_sql/execution.py does.

export const MAX_ROWS = 10000;

// Returns {columns, rows} or {error}. The database should have
// "PRAGMA query_only = 1" set so a generated query cannot change it.
export function runQuery(db, sql, maxRows = MAX_ROWS) {
  if (!sql || !sql.trim()) return { error: "empty query" };
  let stmt;
  try {
    stmt = db.prepare(sql);
    const columns = stmt.getColumnNames();
    const rows = [];
    while (stmt.step()) {
      if (rows.length === maxRows) return { error: `more than ${maxRows} rows` };
      rows.push(stmt.get());
    }
    return { columns, rows };
  } catch (err) {
    return { error: String(err.message || err) };
  } finally {
    if (stmt) stmt.free();
  }
}

function norm(value) {
  if (typeof value === "boolean") return Number(value);
  if (typeof value === "number") return Math.round(value * 100) / 100 + 0;
  if (value instanceof Uint8Array) return Array.from(value, (b) => b.toString(16).padStart(2, "0")).join("");
  return value;
}

const key = (row) => JSON.stringify(row);

function sameRows(gold, pred, ordered) {
  if (ordered) return gold.every((row, i) => key(row) === key(pred[i]));
  const counts = new Map();
  for (const row of gold) counts.set(key(row), (counts.get(key(row)) || 0) + 1);
  for (const row of pred) {
    const k = key(row);
    if (!counts.get(k)) return false;
    counts.set(k, counts.get(k) - 1);
  }
  return true;
}

function* permutations(items) {
  if (items.length <= 1) {
    yield items;
    return;
  }
  for (let i = 0; i < items.length; i++) {
    const rest = [...items.slice(0, i), ...items.slice(i + 1)];
    for (const p of permutations(rest)) yield [items[i], ...p];
  }
}

export function resultsMatch(gold, pred, ordered) {
  const g = gold.map((r) => r.map(norm));
  const p = pred.map((r) => r.map(norm));
  if (g.length !== p.length) return false;
  if (!g.length) return true;
  const width = g[0].length;
  if (p.some((r) => r.length !== width)) return false;
  if (sameRows(g, p, ordered)) return true;
  if (width > 6) return false;
  const identity = [...Array(width).keys()];
  for (const perm of permutations(identity)) {
    if (perm.every((v, i) => v === i)) continue;
    if (sameRows(g, p.map((row) => perm.map((i) => row[i])), ordered)) return true;
  }
  return false;
}

export function hasTopLevelOrderBy(sql) {
  const text = sql.replace(/'(?:[^']|'')*'/g, "''").toLowerCase();
  let depth = 0;
  let found = false;
  for (const match of text.matchAll(/\(|\)|\border\s+by\b/g)) {
    if (match[0] === "(") depth += 1;
    else if (match[0] === ")") depth -= 1;
    else if (depth === 0) found = true;
  }
  return found;
}
