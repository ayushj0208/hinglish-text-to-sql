// Same prompt as hinglish_sql/prompt.py. web/test/crosslang.test.js checks
// the output against fixtures written by the Python code.

export const SYSTEM_PROMPT =
  "You translate questions about a database into SQLite queries. " +
  "Questions may be in English, Hindi written in Latin script, or a mix of both (Hinglish). " +
  "Reply with exactly one SQL query and nothing else.";

const MAX_CELL_CHARS = 40;

const quote = (name) => '"' + name.replaceAll('"', '""') + '"';

function cell(text) {
  if (text === null || text === undefined) return "NULL";
  text = String(text).replaceAll("\n", " ");
  if (text.length > MAX_CELL_CHARS) text = text.slice(0, MAX_CELL_CHARS - 3) + "...";
  return text;
}

function rows(db, sql) {
  const res = db.exec(sql);
  return res.length ? res[0].values : [];
}

// db is a sql.js Database.
export function schemaText(db, sampleRows = 3) {
  const tables = rows(
    db,
    "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid",
  );
  const parts = [];
  for (const [name, sql] of tables) {
    parts.push(sql.trim() + ";");
    if (sampleRows <= 0) continue;
    const cols = rows(db, `PRAGMA table_info(${quote(name)})`).map((r) => r[1]);
    const cells = cols
      .map((c) => `CASE typeof(${quote(c)}) WHEN 'blob' THEN '<blob>' ELSE CAST(${quote(c)} AS TEXT) END`)
      .join(", ");
    const sample = rows(db, `SELECT ${cells} FROM ${quote(name)} LIMIT ${Math.trunc(sampleRows)}`);
    if (!sample.length) continue;
    const lines = [`/* ${sample.length} example rows from ${name}:`, cols.join(" | ")];
    for (const r of sample) lines.push(r.map(cell).join(" | "));
    lines.push("*/");
    parts.push(lines.join("\n"));
  }
  return parts.join("\n");
}

export function userMessage(schema, question, today = null, hints = null) {
  const parts = ["### Database schema", schema];
  if (today) parts.push("", `### Today's date: ${today}`);
  if (hints && hints.length) parts.push("", "### Value hints", ...hints);
  parts.push("", "### Question", question.trim());
  return parts.join("\n");
}

export function buildMessages(schema, question, today = null, hints = null) {
  return [
    { role: "system", content: SYSTEM_PROMPT },
    { role: "user", content: userMessage(schema, question, today, hints) },
  ];
}

const FENCE = /```(?:sql|sqlite)?\s*([\s\S]*?)```/i;

export function extractSql(text) {
  const match = FENCE.exec(text);
  if (match) text = match[1];
  else if (text.includes("```")) text = text.replace(/```(?:sql|sqlite)?/gi, "");
  text = text.trim();
  text = text.replace(/^(?:sql|sqlite|query|answer)\s*:\s*/i, "");
  const statement = text.split(";")[0].trim();
  return statement.split(/\s+/).filter(Boolean).join(" ");
}
