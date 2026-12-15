import { useCallback, useEffect, useRef, useState } from "react";
import { buildMessages } from "./lib/prompt.js";
import { hasTopLevelOrderBy, resultsMatch } from "./lib/sql.js";

// The base model works out of the box. After the Kaggle run, export the
// fine-tuned model to ONNX (see train/kaggle_train.ipynb), upload it, and
// open the page with ?model=<your-repo-id>.
const DEFAULT_MODEL = "onnx-community/Qwen2.5-Coder-1.5B-Instruct";
const SQL_TIMEOUT_MS = 10000;

function useSqlWorker() {
  const worker = useRef(null);
  const pending = useRef(new Map());
  const lastOpen = useRef(null);
  const nextId = useRef(0);

  const start = useCallback(() => {
    worker.current = new Worker(new URL("./sql.worker.js", import.meta.url), { type: "module" });
    worker.current.onmessage = ({ data }) => {
      const entry = pending.current.get(data.id);
      if (!entry) return;
      clearTimeout(entry.timer);
      pending.current.delete(data.id);
      entry.resolve(data);
    };
  }, []);

  const call = useCallback(
    (msg, timeoutMs = 0) =>
      new Promise((resolve) => {
        const id = nextId.current++;
        const entry = { resolve, timer: null };
        if (timeoutMs) {
          entry.timer = setTimeout(async () => {
            pending.current.delete(id);
            worker.current.terminate();
            start();
            if (lastOpen.current) await call({ ...lastOpen.current, bytes: lastOpen.current.bytes.slice(0) });
            resolve({ error: `stopped after ${timeoutMs / 1000} seconds` });
          }, timeoutMs);
        }
        pending.current.set(id, entry);
        worker.current.postMessage({ ...msg, id });
      }),
    [start],
  );

  const open = useCallback(
    (bytes, links, useLinks) => {
      lastOpen.current = { type: "open", bytes, links, useLinks };
      return call({ type: "open", bytes: bytes.slice(0), links, useLinks });
    },
    [call],
  );

  useEffect(() => {
    start();
    return () => worker.current.terminate();
  }, [start]);

  return { open, call };
}

function useModelWorker(onMessage) {
  const worker = useRef(null);
  const handler = useRef(onMessage);
  handler.current = onMessage;
  useEffect(() => {
    worker.current = new Worker(new URL("./model.worker.js", import.meta.url), { type: "module" });
    worker.current.onmessage = ({ data }) => handler.current(data);
    return () => worker.current.terminate();
  }, []);
  return (msg) => worker.current.postMessage(msg);
}

function ResultTable({ result }) {
  if (!result) return null;
  if (result.error) return <p className="error">Error: {result.error}</p>;
  const shown = result.rows.slice(0, 200);
  return (
    <div className="table-wrap">
      <p className="muted">
        {result.rows.length} row{result.rows.length === 1 ? "" : "s"}
        {result.rows.length > shown.length ? `, first ${shown.length} shown` : ""}
      </p>
      <table>
        <thead>
          <tr>{result.columns.map((c, i) => <th key={i}>{c}</th>)}</tr>
        </thead>
        <tbody>
          {shown.map((row, i) => (
            <tr key={i}>{row.map((v, j) => <td key={j}>{v === null ? "NULL" : String(v)}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const params = new URLSearchParams(location.search);
  const [modelId, setModelId] = useState(params.get("model") || DEFAULT_MODEL);
  const [device, setDevice] = useState("auto");
  const [dtype, setDtype] = useState("auto");
  const [modelState, setModelState] = useState({ status: "not loaded" });
  const [progress, setProgress] = useState({});

  const [links, setLinks] = useState(null);
  const [examples, setExamples] = useState([]);
  const [dbName, setDbName] = useState("kirana.sqlite (sample shop)");
  const [isKirana, setIsKirana] = useState(true);
  const [schema, setSchema] = useState("");

  const [question, setQuestion] = useState("");
  const [expected, setExpected] = useState(null);
  const [hints, setHints] = useState([]);
  const [useHints, setUseHints] = useState(true);
  const [raw, setRaw] = useState("");
  const [sql, setSql] = useState("");
  const [busy, setBusy] = useState(false);
  const [genMs, setGenMs] = useState(null);
  const [result, setResult] = useState(null);
  const [verdict, setVerdict] = useState(null);

  const sqlWorker = useSqlWorker();

  const runSql = useCallback(
    async (query) => {
      setVerdict(null);
      const res = await sqlWorker.call({ type: "run", sql: query }, SQL_TIMEOUT_MS);
      setResult(res);
      if (expected && !res.error) {
        const gold = await sqlWorker.call({ type: "run", sql: expected }, SQL_TIMEOUT_MS);
        if (!gold.error) setVerdict(resultsMatch(gold.rows, res.rows, hasTopLevelOrderBy(expected)));
      }
    },
    [sqlWorker, expected],
  );

  const postModel = useModelWorker((msg) => {
    if (msg.type === "progress") {
      const p = msg.progress;
      if (p.status === "progress" && p.file) setProgress((old) => ({ ...old, [p.file]: p.progress }));
    } else if (msg.type === "ready") {
      setModelState({ status: "ready", device: msg.device, dtype: msg.dtype });
    } else if (msg.type === "token") {
      setRaw((r) => r + msg.text);
    } else if (msg.type === "done") {
      setBusy(false);
      setRaw(msg.raw);
      setSql(msg.sql);
      setGenMs(msg.ms);
      runSql(msg.sql);
    } else if (msg.type === "error") {
      setBusy(false);
      setModelState((s) => (s.status === "loading" ? { status: "error", error: msg.message } : s));
      setResult({ error: msg.message });
    }
  });

  useEffect(() => {
    (async () => {
      const [bytes, linkData, exampleData] = await Promise.all([
        fetch("./kirana.sqlite").then((r) => r.arrayBuffer()),
        fetch("./value_links.json").then((r) => r.json()),
        fetch("./examples.json").then((r) => r.json()),
      ]);
      setLinks(linkData);
      setExamples(exampleData);
      const res = await sqlWorker.open(bytes, linkData, true);
      setSchema(res.schema);
    })();
  }, [sqlWorker]);

  useEffect(() => {
    if (!question.trim() || !isKirana) {
      setHints([]);
      return;
    }
    let live = true;
    sqlWorker.call({ type: "hints", question }).then((res) => live && setHints(res.hints || []));
    return () => {
      live = false;
    };
  }, [question, isKirana, sqlWorker]);

  async function onUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    const res = await sqlWorker.open(await file.arrayBuffer(), links, false);
    if (res.error) {
      setResult({ error: `Could not open ${file.name}: ${res.error}` });
      return;
    }
    setDbName(file.name);
    setIsKirana(false);
    setSchema(res.schema);
    setExpected(null);
    setResult(null);
  }

  function loadModel() {
    setProgress({});
    setModelState({ status: "loading" });
    postModel({ type: "load", modelId, device, dtype });
  }

  function ask() {
    setBusy(true);
    setRaw("");
    setSql("");
    setResult(null);
    setVerdict(null);
    const today = isKirana ? links.reference_date : null;
    const messages = buildMessages(schema, question, today, useHints && isKirana ? hints : null);
    postModel({ type: "generate", messages });
  }

  function pickExample(ex) {
    setQuestion(ex.question);
    setExpected(ex.sql);
    setRaw("");
    setSql("");
    setResult(null);
    setVerdict(null);
  }

  const files = Object.entries(progress);
  const loaded = files.length ? files.reduce((s, [, v]) => s + v, 0) / files.length : 0;

  return (
    <main>
      <header>
        <h1>Hinglish text-to-SQL</h1>
        <p>
          Ask a question about a shop's database in Hinglish ("pichle mahine Dilli ke customers ne kitna kharcha
          kiya?"). A small language model writes the SQL, and the query runs here in your browser. Nothing is sent
          to a server.
        </p>
      </header>

      <section className="panel">
        <h2>1. Model</h2>
        <div className="row">
          <label className="grow">
            Model id
            <input value={modelId} onChange={(e) => setModelId(e.target.value)} />
          </label>
          <label>
            Device
            <select value={device} onChange={(e) => setDevice(e.target.value)}>
              <option value="auto">auto</option>
              <option value="webgpu">webgpu</option>
              <option value="wasm">wasm (CPU)</option>
            </select>
          </label>
          <label>
            Weights
            <select value={dtype} onChange={(e) => setDtype(e.target.value)}>
              <option value="auto">auto</option>
              <option value="q4f16">q4f16</option>
              <option value="q4">q4</option>
              <option value="q8">q8</option>
              <option value="fp16">fp16</option>
            </select>
          </label>
          <button onClick={loadModel} disabled={modelState.status === "loading"}>
            {modelState.status === "ready" ? "Reload" : "Load model"}
          </button>
        </div>
        {modelState.status === "loading" && (
          <p className="muted">
            Downloading and starting the model{files.length ? `: ${Math.round(loaded)}%` : "..."} The first load can be
            about a gigabyte; later loads come from the browser cache.
          </p>
        )}
        {modelState.status === "ready" && (
          <p className="muted">
            Ready on {modelState.device} with {modelState.dtype} weights.
          </p>
        )}
        {modelState.status === "error" && <p className="error">Could not load the model: {modelState.error}</p>}
      </section>

      <section className="panel">
        <h2>2. Database</h2>
        <div className="row">
          <span className="grow">Using {dbName}</span>
          <label className="file">
            Use your own SQLite file
            <input type="file" accept=".sqlite,.db,.sqlite3" onChange={onUpload} />
          </label>
        </div>
        {!isKirana && (
          <p className="muted">Value hints and the fixed date are only set up for the sample shop, so they are off.</p>
        )}
        <details>
          <summary>Schema the model sees</summary>
          <pre>{schema}</pre>
        </details>
      </section>

      <section className="panel">
        <h2>3. Question</h2>
        {isKirana && (
          <div className="chips">
            {examples.map((ex) => (
              <button key={ex.question} className="chip" onClick={() => pickExample(ex)}>
                {ex.question}
              </button>
            ))}
          </div>
        )}
        <textarea
          rows={2}
          value={question}
          placeholder="Kal kitne bill bane?"
          onChange={(e) => {
            setQuestion(e.target.value);
            setExpected(null);
          }}
        />
        {isKirana && (
          <div className="hints">
            <label>
              <input type="checkbox" checked={useHints} onChange={(e) => setUseHints(e.target.checked)} /> Add value
              hints to the prompt
            </label>
            {hints.length > 0 ? (
              <pre>{hints.join("\n")}</pre>
            ) : (
              <p className="muted">No words in the question matched a known value, date or number.</p>
            )}
          </div>
        )}
        <button onClick={ask} disabled={busy || modelState.status !== "ready" || !question.trim()}>
          {busy ? "Writing SQL..." : "Write SQL"}
        </button>
        {modelState.status !== "ready" && <span className="muted"> Load a model first, or write SQL yourself below.</span>}
      </section>

      <section className="panel">
        <h2>4. SQL and result</h2>
        {busy && raw && <pre className="stream">{raw}</pre>}
        <textarea rows={3} value={sql} placeholder="SELECT ..." onChange={(e) => setSql(e.target.value)} />
        <div className="row">
          <button onClick={() => runSql(sql)} disabled={!sql.trim()}>
            Run SQL
          </button>
          {genMs !== null && sql && <span className="muted">Generated in {(genMs / 1000).toFixed(1)} s</span>}
          {verdict !== null && (
            <span className={verdict ? "ok" : "error"}>
              {verdict ? "Same result as the reference query" : "Different result from the reference query"}
            </span>
          )}
        </div>
        {expected && (
          <details>
            <summary>Reference query for this example</summary>
            <pre>{expected}</pre>
          </details>
        )}
        {!busy && raw && raw.trim() !== sql && (
          <details>
            <summary>Full model reply</summary>
            <pre>{raw}</pre>
          </details>
        )}
        <ResultTable result={result} />
      </section>
    </main>
  );
}
