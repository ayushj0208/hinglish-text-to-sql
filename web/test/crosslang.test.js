// The browser code must give the same prompt, hints, SQL extraction and
// query results as the Python code. Fixtures come from
// scripts/make_web_fixtures.py.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import initSqlJs from "sql.js";
import { beforeAll, describe, expect, it } from "vitest";
import { Linker } from "../src/lib/linker.js";
import { extractSql, schemaText, userMessage } from "../src/lib/prompt.js";
import { hasTopLevelOrderBy, resultsMatch, runQuery } from "../src/lib/sql.js";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..");
const fixtures = JSON.parse(readFileSync(join(here, "fixtures.json"), "utf8"));
const links = JSON.parse(readFileSync(join(root, "data", "value_links.json"), "utf8"));

let db;
beforeAll(async () => {
  const require = createRequire(import.meta.url);
  const SQL = await initSqlJs({ locateFile: (f) => require.resolve(`sql.js/dist/${f}`) });
  db = new SQL.Database(readFileSync(join(root, "data", "kirana.sqlite")));
  db.exec("PRAGMA query_only = 1");
});

describe("prompt", () => {
  it("builds the same schema text", () => {
    for (const [n, text] of Object.entries(fixtures.schema)) {
      expect(schemaText(db, Number(n))).toBe(text);
    }
  });

  it("builds the same user message", () => {
    for (const { args, text } of fixtures.user_message) {
      expect(userMessage("SCHEMA", ...args)).toBe(text);
    }
  });

  it("extracts the same SQL", () => {
    for (const { text, sql } of fixtures.extract_sql) {
      expect(extractSql(text)).toBe(sql);
    }
  });
});

describe("linker", () => {
  it("gives the same hints for every question", () => {
    const linker = new Linker(links, db);
    const mismatches = fixtures.hints.filter(({ question, hints }) => {
      return JSON.stringify(linker.hints(question)) !== JSON.stringify(hints);
    });
    expect(mismatches.slice(0, 3)).toEqual([]);
    expect(fixtures.hints.length).toBeGreaterThan(1000);
  });
});

describe("sql", () => {
  it("returns the same rows as Python's sqlite3", () => {
    for (const q of fixtures.queries) {
      const res = runQuery(db, q.sql);
      expect(res.error).toBeUndefined();
      expect(res.rows.length).toBe(q.row_count);
      const rounded = res.rows.slice(0, q.rows.length).map((r) =>
        r.map((v) => (typeof v === "number" ? Math.round(v * 100) / 100 : v)),
      );
      expect(resultsMatch(q.rows, rounded, true), q.sql).toBe(true);
    }
  });

  it("refuses writes", () => {
    expect(runQuery(db, "DELETE FROM customers").error).toMatch(/readonly|read-only|query_only/i);
    expect(runQuery(db, "SELECT COUNT(*) FROM customers").rows[0][0]).toBe(120);
  });

  it("matches results the way the Python scorer does", () => {
    expect(resultsMatch([[1, "a"], [2, "b"]], [[2, "b"], [1, "a"]], false)).toBe(true);
    expect(resultsMatch([[1, "a"], [2, "b"]], [[2, "b"], [1, "a"]], true)).toBe(false);
    expect(resultsMatch([[1, "a"]], [["a", 1]], false)).toBe(true);
    expect(resultsMatch([[10.004]], [[10]], false)).toBe(true);
    expect(resultsMatch([[1], [1]], [[1]], false)).toBe(false);
    expect(resultsMatch([["1"]], [[1]], false)).toBe(false);
  });

  it("finds a top-level ORDER BY only", () => {
    expect(hasTopLevelOrderBy("SELECT a FROM t ORDER BY a")).toBe(true);
    expect(hasTopLevelOrderBy("SELECT a FROM (SELECT a FROM t ORDER BY a)")).toBe(false);
    expect(hasTopLevelOrderBy("SELECT 'order by' FROM t")).toBe(false);
  });
});
