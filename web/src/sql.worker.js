// Runs SQL off the main thread so a slow query can be stopped by
// terminating this worker.
import initSqlJs from "sql.js";
import wasmUrl from "sql.js/dist/sql-wasm.wasm?url";
import { Linker } from "./lib/linker.js";
import { schemaText } from "./lib/prompt.js";
import { runQuery } from "./lib/sql.js";

let db = null;
let linker = null;
let links = null;

async function open(bytes, useLinks) {
  const SQL = await initSqlJs({ locateFile: () => wasmUrl });
  if (db) db.close();
  db = new SQL.Database(new Uint8Array(bytes));
  db.exec("PRAGMA query_only = 1");
  linker = useLinks && links ? new Linker(links, db) : null;
  return schemaText(db, 3);
}

self.onmessage = async ({ data }) => {
  const reply = (msg) => self.postMessage({ id: data.id, ...msg });
  try {
    if (data.type === "open") {
      links = data.links ?? links;
      reply({ schema: await open(data.bytes, data.useLinks) });
    } else if (data.type === "hints") {
      reply({ hints: linker ? linker.hints(data.question) : [] });
    } else if (data.type === "run") {
      reply(runQuery(db, data.sql));
    }
  } catch (err) {
    reply({ error: String(err.message || err) });
  }
};
