// Loading a model with transformers.js and turning a question into SQL.
// Used by the web worker, and by test/generate.test.js with a tiny local
// model so the same code runs in CI without a download.
import { pipeline, TextStreamer } from "@huggingface/transformers";
import { extractSql } from "./prompt.js";

export const MAX_NEW_TOKENS = 256;

export async function loadGenerator(modelId, { dtype = "q4", device = "wasm", onProgress } = {}) {
  return pipeline("text-generation", modelId, {
    dtype,
    device,
    progress_callback: onProgress,
  });
}

export async function generateSql(generator, messages, { onText, maxNewTokens = MAX_NEW_TOKENS } = {}) {
  const streamer = onText
    ? new TextStreamer(generator.tokenizer, { skip_prompt: true, skip_special_tokens: true, callback_function: onText })
    : undefined;
  const output = await generator(messages, { max_new_tokens: maxNewTokens, do_sample: false, streamer });
  const raw = output[0].generated_text.at(-1).content;
  return { raw, sql: extractSql(raw) };
}
