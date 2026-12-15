"""Convert HinglishDB's dev/test JSON into this repo's evaluation format.

HinglishDB (Hinglish questions over BIRD databases) is useful as an outside
test set. Its repository has no LICENSE file, so this repo does not include
its data: download dev.json and test.json yourself, and the BIRD databases
they use (the test split uses codebase_comments, airline, cookbook,
mental_health_survey and movie from BIRD's train set).

  python scripts/convert_hinglishdb.py --input test.json --split test \\
      --out data/hinglishdb/test.jsonl --db-dir bird/train_databases

With --db-dir, every gold query is run and pairs whose gold query fails or
whose database is missing are dropped and counted.

The summary also counts how many translations fail the checks used for the
Spider translations (scripts/translate_spider.py): a number or a quoted
value that the SQL needs is missing, the reply is still English, and so on.
Those pairs are kept; the count is a rough measure of translation quality.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hinglish_sql.evaluate import resolve_db  # noqa: E402
from hinglish_sql.execution import execute  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from translate_spider import check  # noqa: E402

REQUIRED = ("db_id", "question_hinglish", "completion")


def convert(rows: list[dict], split: str) -> list[dict]:
    out = []
    for i, row in enumerate(rows):
        missing = [k for k in REQUIRED if not row.get(k)]
        if missing:
            raise ValueError(f"row {i} is missing {missing}")
        out.append({
            "id": f"hinglishdb-{split}-{i:04d}",
            "db_id": row["db_id"],
            "question": row["question_hinglish"].strip(),
            "sql": row["completion"].strip().rstrip(";"),
            "question_en": row.get("question_en", ""),
        })
    return out


def validate(examples: list[dict], db_dir: Path) -> tuple[list[dict], dict[str, int]]:
    kept, dropped = [], {}
    for ex in examples:
        try:
            db = resolve_db(db_dir, ex["db_id"])
        except FileNotFoundError:
            reason = "database missing"
        else:
            res = execute(db, ex["sql"], timeout_s=30)
            reason = None if res.ok else "gold query failed"
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            kept.append(ex)
    return kept, dropped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--db-dir", type=Path)
    args = p.parse_args()

    examples = convert(json.loads(Path(args.input).read_text(encoding="utf-8")), args.split)
    flags: dict[str, int] = {}
    for ex in examples:
        reason = check(ex["question_en"], ex["sql"], ex["question"])
        if reason:
            flags[reason] = flags.get(reason, 0) + 1
    summary = {"input": len(examples), "translation_check_flags": flags}
    if args.db_dir:
        examples, dropped = validate(examples, args.db_dir)
        summary["dropped"] = dropped
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    summary["written"] = len(examples)
    summary["databases"] = sorted({ex["db_id"] for ex in examples})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
