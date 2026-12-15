"""Training-side checks. Skipped when transformers is not installed."""

import json
import sys
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from hinglish_sql.evaluate import Context, load_jsonl  # noqa: E402
from make_tiny_model import build_tokenizer  # noqa: E402
from train_lora import Collator, encode_example  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    return build_tokenizer(800)


@pytest.fixture(scope="module")
def example():
    ctx = Context(ROOT / "data", use_hints=True)
    rows = load_jsonl(ROOT / "data" / "kirana" / "train.jsonl")
    return next(ex for ex in rows if ctx.hints(ex["db_id"], ex["question"]))


def test_only_the_sql_is_trained_on(tokenizer, example):
    ctx = Context(ROOT / "data", use_hints=True)
    enc = encode_example(tokenizer, example, ctx, use_hints=True, max_length=4096)
    trained = [t for t, lab in zip(enc["input_ids"], enc["labels"]) if lab != -100]
    text = tokenizer.decode(trained)
    assert text.startswith(example["sql"])
    assert text.rstrip().endswith("<|im_end|>")
    first = enc["labels"].index(next(lab for lab in enc["labels"] if lab != -100))
    assert all(lab == -100 for lab in enc["labels"][:first])
    prompt = tokenizer.decode(enc["input_ids"][:first])
    assert "### Question" in prompt and "### Value hints" in prompt


def test_hints_can_be_left_out(tokenizer, example):
    ctx = Context(ROOT / "data", use_hints=True)
    enc = encode_example(tokenizer, example, ctx, use_hints=False, max_length=4096)
    assert "### Value hints" not in tokenizer.decode(enc["input_ids"])


def test_too_long_examples_are_skipped_not_cut(tokenizer, example):
    ctx = Context(ROOT / "data", use_hints=True)
    assert encode_example(tokenizer, example, ctx, use_hints=False, max_length=50) is None


def test_collator_pads_labels_with_ignore_index():
    pytest.importorskip("torch")
    batch = Collator(pad_id=0)([
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
        {"input_ids": [5], "labels": [5]},
    ])
    assert batch["input_ids"].tolist() == [[5, 6, 7], [5, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [5, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


