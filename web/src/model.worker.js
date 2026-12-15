import { generateSql, loadGenerator } from "./lib/generate.js";

let generator = null;
let loadedKey = null;

async function hasWebGpu() {
  if (!navigator.gpu) return false;
  try {
    return Boolean(await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      const device = data.device === "auto" ? ((await hasWebGpu()) ? "webgpu" : "wasm") : data.device;
      // q4 is what train/export_onnx.py writes, and onnx-community models ship it too.
      const dtype = data.dtype === "auto" ? "q4" : data.dtype;
      const key = `${data.modelId}|${device}|${dtype}`;
      if (key !== loadedKey) {
        generator = null;
        generator = await loadGenerator(data.modelId, {
          dtype,
          device,
          onProgress: (p) => self.postMessage({ type: "progress", progress: p }),
        });
        loadedKey = key;
      }
      self.postMessage({ type: "ready", device, dtype });
    } else if (data.type === "generate") {
      const started = performance.now();
      const result = await generateSql(generator, data.messages, {
        onText: (text) => self.postMessage({ type: "token", text }),
      });
      self.postMessage({ type: "done", ...result, ms: Math.round(performance.now() - started) });
    }
  } catch (err) {
    self.postMessage({ type: "error", message: String(err.message || err) });
  }
};
