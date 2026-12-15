// Copies the database and value aliases from the Python side into public/,
// so there is one source of truth for both, and picks example questions
// (one per template) from the held-out test split.
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const data = join(web, "..", "data");
const pub = join(web, "public");
mkdirSync(pub, { recursive: true });
for (const name of ["kirana.sqlite", "value_links.json"]) {
  copyFileSync(join(data, name), join(pub, name));
}

const seen = new Set();
const examples = [];
for (const line of readFileSync(join(data, "kirana", "test.jsonl"), "utf8").split("\n")) {
  if (!line.trim()) continue;
  const ex = JSON.parse(line);
  if (seen.has(ex.template_id)) continue;
  seen.add(ex.template_id);
  examples.push({ question: ex.question, sql: ex.sql });
}
writeFileSync(join(pub, "examples.json"), JSON.stringify(examples, null, 1) + "\n");
