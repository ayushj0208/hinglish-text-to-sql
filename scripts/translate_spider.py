"""Translate English text-to-SQL questions (Spider format) into Hinglish
with a local LLM, and keep only translations that pass checks.

Spider gives English questions over 200 databases. Machine translation adds
schema variety that the kirana templates cannot. Every output is checked,
and everything dropped is logged with the reason:

  devanagari   the reply used Hindi script, not Latin letters
  english      the reply has no Hindi words, so it was not translated
  number       a number from the English question is missing
  value        a quoted value from the SQL that appears in the question is missing
  length       the reply is far shorter or longer than the question
  empty        no reply

Backends:
  --backend openai  any OpenAI-compatible server, for example Ollama:
                    ollama serve; ollama pull qwen2.5:7b-instruct
  --backend hf      a transformers model on a GPU (used in the Kaggle notebook)

  python scripts/translate_spider.py --input spider/train_spider.json \\
      --out data/spider_hinglish/train.jsonl --backend openai --model qwen2.5:7b-instruct
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

# Each style asks for a different kind of Hinglish so the training data is
# not all written one way.
STYLES = {
    "casual": (
        "Rewrite the question in casual Hinglish, the way someone in India would type it in a chat: "
        "Hindi words in Latin letters mixed with English words."
    ),
    "hindi_heavy": (
        "Rewrite the question in Hinglish that is mostly Hindi (written in Latin letters), "
        "keeping only technical words and names in English."
    ),
    "short": "Rewrite the question as a short, informal Hinglish query (Hindi in Latin letters mixed with English).",
}

RULES = (
    "Keep every number, name and quoted value exactly as written. "
    "Do not use Devanagari script. Do not answer the question. "
    "Reply with the rewritten question only."
)

# Common Hindi function words. A real Hinglish question almost always has
# at least one of these; a reply without any is untranslated English.
HINDI_WORDS = {
    "hai", "hain", "ka", "ke", "ki", "ko", "se", "mein", "me", "main", "kya", "kaun", "kon", "kitne", "kitna",
    "kitni", "sabhi", "sab", "wale", "wala", "wali", "batao", "bataiye", "dikhao", "konsa", "kaunsa", "jinke",
    "jinka", "jo", "aur", "ya", "nahi", "nahin", "liye", "kab", "kahan", "kaise", "kis", "kisne", "unke",
    "unka", "inke", "sabse", "zyada", "jyada", "kam", "har", "ek", "hota", "hote", "kitnay", "karo", "kijiye",
}

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
SQL_STRING = re.compile(r"'((?:[^']|'')*)'|\"([^\"]*)\"")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def sql_values(sql: str) -> list[str]:
    out = []
    for single, double in SQL_STRING.findall(sql):
        value = (single or double).replace("''", "'").strip("%").strip()
        if value:
            out.append(value)
    return out


def check(english: str, sql: str, hinglish: str) -> str | None:
    """Return the reason to drop a translation, or None to keep it."""
    text = hinglish.strip()
    if not text:
        return "empty"
    if DEVANAGARI.search(text):
        return "devanagari"
    if not HINDI_WORDS.intersection(words(text)):
        return "english"
    have = set(NUMBER.findall(text.replace(",", "")))
    if any(n not in have for n in NUMBER.findall(english.replace(",", ""))):
        return "number"
    lower = text.lower()
    for value in sql_values(sql):
        if value.lower() in english.lower() and value.lower() not in lower:
            return "value"
    ratio = len(text) / max(len(english), 1)
    if not 0.5 <= ratio <= 2.5:
        return "length"
    return None


def clean_reply(reply: str) -> str:
    lines = reply.strip().splitlines()
    text = lines[0] if lines else ""
    text = re.sub(r"^(?:hinglish|rewritten question|question)\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    return text.strip().strip('"').strip()


def messages_for(question: str, style: str) -> list[dict]:
    return [
        {"role": "system", "content": f"{STYLES[style]} {RULES}"},
        {"role": "user", "content": question},
    ]


class OpenAIBackend:
    def __init__(self, base_url: str, model: str, timeout: float = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout

    def __call__(self, batch: list[list[dict]]) -> list[str]:
        replies = []
        for messages in batch:
            body = json.dumps({"model": self.model, "messages": messages, "temperature": 0.7}).encode()
            req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                replies.append(json.load(resp)["choices"][0]["message"]["content"])
        return replies


class HFBackend:
    def __init__(self, model: str, max_new_tokens: int = 96):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16, device_map="auto")
        self.max_new_tokens = max_new_tokens

    def __call__(self, batch: list[list[dict]]) -> list[str]:
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9)
        new = out[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(new, skip_special_tokens=True)


def translate(rows: list[dict], backend, styles: list[str], seed: int, batch_size: int = 8):
    """Yield (kept_record or None, dropped_record or None) for each row."""
    rng = random.Random(seed)
    jobs = [(i, row, rng.choice(styles)) for i, row in enumerate(rows)]
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        replies = backend([messages_for(row["question"], style) for _, row, style in chunk])
        for (i, row, style), reply in zip(chunk, replies):
            text = clean_reply(reply)
            reason = check(row["question"], row["query"], text)
            base = {"source_index": i, "db_id": row["db_id"], "style": style, "question_en": row["question"]}
            if reason:
                yield None, {**base, "reason": reason, "reply": reply}
            else:
                yield {**base, "id": f"spider-hi-{i:05d}", "question": text, "sql": row["query"]}, None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="Spider JSON file (train_spider.json, dev.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--backend", choices=["openai", "hf"], default="openai")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--styles", nargs="+", default=list(STYLES), choices=list(STYLES))
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    rows = json.loads(Path(args.input).read_text(encoding="utf-8"))[: args.limit]
    backend = OpenAIBackend(args.base_url, args.model) if args.backend == "openai" else HFBackend(args.model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dropped_path = out.with_name(out.stem + ".dropped.jsonl")
    kept = dropped = 0
    reasons: dict[str, int] = {}
    with open(out, "w", encoding="utf-8") as fk, open(dropped_path, "w", encoding="utf-8") as fd:
        for rec, drop in translate(rows, backend, args.styles, args.seed, args.batch_size):
            if rec:
                fk.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
            else:
                fd.write(json.dumps(drop, ensure_ascii=False) + "\n")
                dropped += 1
                reasons[drop["reason"]] = reasons.get(drop["reason"], 0) + 1
            if (kept + dropped) % 200 == 0:
                print(f"{kept + dropped}/{len(rows)} done, kept {kept}", file=sys.stderr)
    print(json.dumps({"input": len(rows), "kept": kept, "dropped": dropped, "reasons": reasons}, indent=2))


if __name__ == "__main__":
    main()
