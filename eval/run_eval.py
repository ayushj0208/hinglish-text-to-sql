"""Evaluate a predictor on a test file by execution accuracy.

Examples:
  python eval/run_eval.py --predictor gold --data data/kirana/test.jsonl
  python eval/run_eval.py --predictor retrieval --data data/kirana/test.jsonl
  python eval/run_eval.py --predictor openai --model qwen2.5-coder:1.5b \\
      --base-url http://localhost:11434/v1 --data data/kirana/test.jsonl --hints
  python eval/run_eval.py --predictor hf --model Qwen/Qwen2.5-Coder-1.5B-Instruct \\
      --data data/kirana/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hinglish_sql.evaluate import Context, evaluate, load_jsonl, summarize, write_records  # noqa: E402
from hinglish_sql.linker import Linker  # noqa: E402
from hinglish_sql.predictors import (  # noqa: E402
    GoldPredictor,
    HFPredictor,
    OpenAICompatiblePredictor,
    RetrievalPredictor,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Execution-accuracy evaluation")
    p.add_argument("--predictor", required=True, choices=["gold", "retrieval", "openai", "hf"])
    p.add_argument("--data", required=True, nargs="+", help="one or more JSONL files")
    p.add_argument("--db-dir", default=str(ROOT / "data"))
    p.add_argument("--train", default=str(ROOT / "data/kirana/train.jsonl"), help="retrieval index")
    p.add_argument("--model", help="model id or path (openai, hf)")
    p.add_argument("--adapter", help="LoRA adapter path (hf)")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--hints", action="store_true", help="add value-linking hints to the prompt")
    p.add_argument("--sample-rows", type=int, default=3)
    p.add_argument("--limit", type=int, help="only the first N examples per file")
    p.add_argument("--name", help="run name for the output files")
    p.add_argument("--out-dir", default=str(ROOT / "eval/results"))
    args = p.parse_args()

    examples_by_file = {}
    for path in args.data:
        rows = load_jsonl(path)
        examples_by_file[path] = rows[: args.limit] if args.limit else rows
    all_examples = [e for rows in examples_by_file.values() for e in rows]

    db_dir = Path(args.db_dir)
    if args.predictor == "gold":
        predictor = GoldPredictor(all_examples)
    elif args.predictor == "retrieval":
        kirana_db = db_dir / "kirana.sqlite"
        predictor = RetrievalPredictor(load_jsonl(args.train), Linker(db_path=kirana_db))
    elif args.predictor == "openai":
        predictor = OpenAICompatiblePredictor(args.base_url, args.model)
    else:
        predictor = HFPredictor(args.model, adapter=args.adapter, load_in_4bit=args.load_in_4bit)

    ctx = Context(db_dir, sample_rows=args.sample_rows, use_hints=args.hints)
    run_name = args.name or "-".join(
        x for x in [args.predictor, (args.model or "").replace("/", "_").replace(":", "_"), "hints" if args.hints else ""] if x
    )
    out_dir = Path(args.out_dir)
    report = {
        "run": run_name,
        "predictor": args.predictor,
        "model": args.model,
        "adapter": args.adapter,
        "hints": args.hints,
        "command": " ".join(["python", *sys.argv]),
        "python": platform.python_version(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results": {},
    }
    for path, rows in examples_by_file.items():
        name = Path(path).stem
        print(f"{run_name} on {path} ({len(rows)} examples)")
        records = evaluate(rows, predictor, ctx)
        summary = summarize(records)
        report["results"][path if not Path(path).is_absolute() else name] = summary
        write_records(records, out_dir / run_name / f"{name}.records.jsonl")
        print(json.dumps(summary, indent=2))
    (out_dir / run_name).mkdir(parents=True, exist_ok=True)
    (out_dir / run_name / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
