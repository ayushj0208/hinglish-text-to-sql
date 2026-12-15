"""Write web/test/fixtures.json: what the Python code produces for the
schema prompt, the value hints, SQL extraction and gold query results.

The browser code must produce the same, and web/test/crosslang.test.js
checks that it does. Run this after changing the Python side:
  python3 scripts/make_web_fixtures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hinglish_sql.evaluate import load_jsonl  # noqa: E402
from hinglish_sql.execution import execute  # noqa: E402
from hinglish_sql.linker import Linker  # noqa: E402
from hinglish_sql.prompt import extract_sql, schema_text, user_message  # noqa: E402

DB = ROOT / "data" / "kirana.sqlite"
OUT = ROOT / "web" / "test" / "fixtures.json"
MAX_ROWS = 25

EXTRA_QUESTIONS = [
    "pichle mahine Dilli ke customers ne kitna kharcha kiya",
    "12 november ko kitne bill bane",
    "pichle 7 din mein kitni bikri hui",
    "pichle das din ka total",
    "do hazaar se zyada ke bill",
    "5 hazaar se upar udhaar kiska hai",
    "paanch sau rupaye se mehnga saman",
    "mai kal ki bikri dekhna chahta hu",
    "batado ek baar",
    "Salt Lake wale customers ke naam",
    "2025 mein kitne naye customers jude",
    "is hafte UPI se kitne bill aaye",
    "pichle saal ka total",
    "31 february ko kya hua",
    "1,250 se mehnge products",
    "",
]

EXTRACT_CASES = [
    "SELECT 1",
    "```sql\nSELECT name FROM customers;\n```",
    "Here is the query:\n```sql\nSELECT COUNT(*)\nFROM bills\n```\nThis counts bills.",
    "```sql\nSELECT name FROM products WHERE price > 100",
    "SQL: SELECT * FROM udhaar; SELECT 2",
    "query:   select   name\n  from   suppliers  ",
]


def json_value(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, bytes):
        return "<blob>"
    return v


def main() -> None:
    linker = Linker(db_path=DB)
    data_dir = ROOT / "data" / "kirana"
    examples = []
    for name in ("train", "dev", "test", "freeform_claude"):
        examples += load_jsonl(data_dir / f"{name}.jsonl")

    questions = [ex["question"] for ex in examples] + EXTRA_QUESTIONS
    queries = []
    for ex in examples:
        if ex["id"].startswith("kirana-") and int(ex["id"].split("-")[1]) % 7:
            continue
        rows = execute(DB, ex["sql"]).rows
        queries.append({
            "sql": ex["sql"],
            "row_count": len(rows),
            "rows": [[json_value(v) for v in row] for row in rows[:MAX_ROWS]],
        })

    fixtures = {
        "reference_date": linker.reference_date.isoformat(),
        "schema": {str(n): schema_text(DB, n) for n in (0, 3)},
        "user_message": [
            {"args": [q, today, hints], "text": user_message("SCHEMA", q, today, hints)}
            for q, today, hints in [
                ("  Kitne customers hain?  ", None, None),
                ("aaj ki bikri", "2026-11-30", None),
                ("Dilli ke grahak", "2026-11-30", linker.hints("Dilli ke grahak")),
            ]
        ],
        "extract_sql": [{"text": t, "sql": extract_sql(t)} for t in EXTRACT_CASES],
        "hints": [{"question": q, "hints": linker.hints(q)} for q in questions],
        "queries": queries,
    }
    OUT.write_text(json.dumps(fixtures, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(questions)} questions, {len(queries)} queries")


if __name__ == "__main__":
    main()
