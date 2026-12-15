"""Ways to turn a question into SQL, all behind one predict() method.

- GoldPredictor returns the reference query (checks the harness itself).
- RetrievalPredictor is a non-neural baseline: it finds the most similar
  training question and swaps in the values linked from the new question.
- OpenAICompatiblePredictor calls any OpenAI-style chat endpoint, such as a
  local Ollama server.
- HFPredictor runs a Hugging Face causal LM, optionally with a LoRA adapter.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

from .linker import Linker, normalize
from .prompt import build_messages


class GoldPredictor:
    name = "gold"

    def __init__(self, examples: list[dict]):
        self.by_question = {(e["db_id"], e["question"]): e["sql"] for e in examples}

    def predict(self, question, db_id, **_):
        return self.by_question[(db_id, question)]


def _ngrams(text: str, n_min: int = 3, n_max: int = 5) -> Counter:
    text = f" {normalize(text)} "
    grams: Counter = Counter()
    for n in range(n_min, n_max + 1):
        for i in range(len(text) - n + 1):
            grams[text[i : i + n]] += 1
    return grams


class RetrievalPredictor:
    """Nearest training question by character n-gram TF-IDF, plus value swap."""

    name = "retrieval"

    def __init__(self, train: list[dict], linker: Linker):
        self.train = train
        self.linker = linker
        docs = [_ngrams(e["question"]) for e in train]
        df: Counter = Counter()
        for d in docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {g: math.log((1 + n) / (1 + c)) + 1 for g, c in df.items()}
        self.vectors = [self._weigh(d) for d in docs]

    def _weigh(self, grams: Counter) -> dict[str, float]:
        vec = {g: c * self.idf.get(g, 0.0) for g, c in grams.items() if g in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {g: v / norm for g, v in vec.items()}

    def nearest(self, question: str) -> dict:
        """The most similar training example, never the question itself."""
        q = self._weigh(_ngrams(question))
        best, best_score = 0, -1.0
        for i, vec in enumerate(self.vectors):
            if self.train[i]["question"] == question:
                continue
            score = sum(w * vec.get(g, 0.0) for g, w in q.items())
            if score > best_score:
                best, best_score = i, score
        return self.train[best]

    def predict(self, question, db_id, **_):
        match = self.nearest(question)
        sql = match["sql"]
        old = self.linker.link(match["question"])
        new = self.linker.link(question)

        def swap(sql: str, before: str, after: str, quoted: bool) -> str:
            if quoted:
                return sql.replace(f"'{before}'", f"'{after}'")
            return re.sub(rf"\b{re.escape(before)}\b", after, sql)

        new_values = [l for l in new if l.kind == "value"]
        for link in [l for l in old if l.kind == "value"]:
            for cand in new_values:
                if set(cand.columns) & set(link.columns):
                    sql = swap(sql, link.value, cand.value, quoted=True)
                    new_values.remove(cand)
                    break
        old_dates = [l for l in old if l.kind == "date"]
        new_dates = [l for l in new if l.kind == "date"]
        for a, b in zip(old_dates, new_dates):
            sql = swap(sql, a.value, b.value, quoted=True)
            sql = swap(sql, a.end, b.end, quoted=True)

        def numbers(q: str, links) -> list[str]:
            nums = [l.value for l in links if l.kind == "number"]
            nums += re.findall(r"\b\d+\b", normalize(q))
            return nums

        for a, b in zip(numbers(match["question"], old), numbers(question, new)):
            sql = swap(sql, a, b, quoted=False)
        return sql


class OpenAICompatiblePredictor:
    """Chat completions over HTTP, e.g. Ollama at http://localhost:11434/v1."""

    name = "openai"

    def __init__(self, base_url: str, model: str, api_key: str = "none", max_tokens: int = 256, timeout: float = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout

    def predict(self, question, schema, today=None, hints=None, **_):
        body = {
            "model": self.model,
            "messages": build_messages(schema, question, today, hints),
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


class HFPredictor:
    """Greedy decoding with transformers. Needs torch and transformers."""

    name = "hf"

    def __init__(self, model: str, adapter: str | None = None, load_in_4bit: bool = False, max_new_tokens: int = 256, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        kwargs = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
            kwargs["device_map"] = {"": 0}
        elif torch.cuda.is_available():
            kwargs["dtype"] = torch.float16
            kwargs["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        if device:
            self.model.to(device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def predict(self, question, schema, today=None, hints=None, **_):
        messages = build_messages(schema, question, today, hints)
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def load_train(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
