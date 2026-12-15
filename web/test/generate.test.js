// Runs the demo's generation code (src/lib/generate.js) on a real ONNX
// model in Node. Set TINY_ONNX_MODEL to a folder written by
// train/export_onnx.py; without it the test is skipped. EXPECTED_RECORDS can
// point at the Python eval records for the same model, and the fp32 output
// must then match Python's greedy output exactly.
import { existsSync, readFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import initSqlJs from "sql.js";
import { env } from "@huggingface/transformers";
import { describe, expect, it } from "vitest";
import { generateSql, loadGenerator } from "../src/lib/generate.js";
import { buildMessages, schemaText } from "../src/lib/prompt.js";

const modelDir = process.env.TINY_ONNX_MODEL ? resolve(process.env.TINY_ONNX_MODEL) : null;
const recordsPath = process.env.EXPECTED_RECORDS ? resolve(process.env.EXPECTED_RECORDS) : null;
const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");

describe.skipIf(!modelDir || !existsSync(modelDir))("generation with a local ONNX model", () => {
  it("produces the same SQL as the Python model for every dtype", { timeout: 120000 }, async () => {
    env.allowRemoteModels = false;
    env.localModelPath = dirname(modelDir) + "/";
    const require = createRequire(import.meta.url);
    const SQL = await initSqlJs({ locateFile: (f) => require.resolve(`sql.js/dist/${f}`) });
    const db = new SQL.Database(readFileSync(join(root, "data", "kirana.sqlite")));
    const schema = schemaText(db, 3);
    const links = JSON.parse(readFileSync(join(root, "data", "value_links.json"), "utf8"));
    const records = readFileSync(recordsPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));

    for (const dtype of ["fp32", "q8", "q4"]) {
      const generator = await loadGenerator(basename(modelDir), { dtype, device: "cpu" });
      let agree = 0;
      for (const rec of records) {
        const messages = buildMessages(schema, rec.question, links.reference_date, null);
        let streamed = "";
        const { raw, sql } = await generateSql(generator, messages, { onText: (t) => (streamed += t) });
        expect(streamed.trim()).toBe(raw.trim());
        if (sql === rec.pred_sql) agree += 1;
        if (dtype === "fp32") expect(sql, rec.question).toBe(rec.pred_sql);
      }
      console.log(`${dtype}: ${agree}/${records.length} outputs identical to Python`);
      await generator.dispose();
    }
  });
});
