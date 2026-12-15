"""LoRA / QLoRA fine-tuning for text-to-SQL with the shared prompt format.

Only the SQL answer is trained on; the prompt tokens are masked out of the
loss. Examples longer than --max-length are skipped, not truncated, so the
model never learns from a cut-off query.

On a Kaggle T4 (see train/kaggle_train.ipynb):
  python train/train_lora.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct \\
      --train-files data/kirana/train.jsonl --eval-file data/kirana/dev.jsonl \\
      --output-dir runs/kirana-1.5b --load-in-4bit --fp16 --gradient-checkpointing
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hinglish_sql.evaluate import Context, load_jsonl  # noqa: E402
from hinglish_sql.prompt import build_messages  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode_example(tokenizer, ex: dict, ctx: Context, use_hints: bool, max_length: int):
    hints = ctx.hints(ex["db_id"], ex["question"]) if use_hints else None
    messages = build_messages(ctx.schema(ex["db_id"]), ex["question"], ctx.today(ex["db_id"]), hints)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": ex["sql"]}], tokenize=False
    )
    if not full.startswith(prompt):
        raise ValueError("chat template does not extend the prompt; cannot mask it")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt tokens change when the answer is appended; cannot mask it")
    if len(full_ids) > max_length:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


def build_dataset(tokenizer, files, ctx_by_file, hints_prob, max_length, seed):
    rng = random.Random(seed)
    rows, skipped = [], 0
    for path in files:
        ctx = ctx_by_file[path]
        for ex in load_jsonl(path):
            use_hints = rng.random() < hints_prob
            enc = encode_example(tokenizer, ex, ctx, use_hints, max_length)
            if enc is None:
                skipped += 1
            else:
                rows.append(enc)
    rng.shuffle(rows)
    return rows, skipped


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        width = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            pad = width - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }


def main() -> None:
    p = argparse.ArgumentParser(description="LoRA fine-tuning for Hinglish text-to-SQL")
    p.add_argument("--model", required=True)
    p.add_argument("--train-files", nargs="+", required=True)
    p.add_argument("--db-dirs", nargs="+", help="one per train file; default data/")
    p.add_argument("--eval-file")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--hints-prob", type=float, default=0.0, help="share of examples that get value hints")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--resume", action="store_true", help="resume from the last checkpoint in --output-dir")
    args = p.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    db_dirs = args.db_dirs or [str(ROOT / "data")] * len(args.train_files)
    if len(db_dirs) != len(args.train_files):
        p.error("--db-dirs needs one entry per train file")
    ctx_by_file = {f: Context(Path(d), use_hints=True) for f, d in zip(args.train_files, db_dirs)}
    train_rows, skipped = build_dataset(tokenizer, args.train_files, ctx_by_file, args.hints_prob, args.max_length, args.seed)
    eval_rows = None
    if args.eval_file:
        eval_ctx = {args.eval_file: Context(Path(db_dirs[0]), use_hints=True)}
        eval_rows, _ = build_dataset(tokenizer, [args.eval_file], eval_ctx, args.hints_prob, args.max_length, args.seed)
    lengths = sorted(len(r["input_ids"]) for r in train_rows)
    print(f"train examples: {len(train_rows)}, skipped as too long: {skipped}, "
          f"tokens median {lengths[len(lengths) // 2]} max {lengths[-1]}")

    model_kwargs = {}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        )
        model_kwargs["device_map"] = {"": 0}
    elif torch.cuda.is_available():
        model_kwargs["dtype"] = torch.bfloat16 if args.bf16 else torch.float16
        model_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    targets = [t for t in LORA_TARGETS if any(n.endswith(t) for n, _ in model.named_modules())]
    model = get_peft_model(
        model,
        LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=targets, task_type="CAUSAL_LM"),
    )
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if eval_rows else "no",
        eval_steps=args.save_steps if eval_rows else None,
        fp16=args.fp16,
        bf16=args.bf16,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_rows,
        eval_dataset=eval_rows,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    final = Path(args.output_dir) / "adapter"
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    history = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    (Path(args.output_dir) / "log_history.json").write_text(json.dumps(history, indent=2) + "\n")
    (Path(args.output_dir) / "train_args.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    print(f"saved adapter to {final}")


if __name__ == "__main__":
    main()
