"""How often the value hints contain the values the gold SQL needs.

For each question, every quoted value in the gold query (a city, a product
name, a date) is looked up among the values and dates in the hints. A
missing value means the model has to get it right on its own.

  python eval/hint_coverage.py data/kirana/dev.jsonl data/kirana/test.jsonl data/kirana/freeform_claude.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hinglish_sql.evaluate import load_jsonl  # noqa: E402
from hinglish_sql.linker import Linker  # noqa: E402

QUOTED = re.compile(r"'((?:[^']|'')*)'")


def coverage(examples: list[dict], linker: Linker) -> dict:
    needed = found = full = 0
    for ex in examples:
        values = {v.replace("''", "'") for v in QUOTED.findall(ex["sql"])}
        linked = set()
        for link in linker.link(ex["question"]):
            linked.add(link.value)
            if link.end:
                linked.add(link.end)
        hit = values & linked
        needed += len(values)
        found += len(hit)
        full += hit == values
    return {
        "questions": len(examples),
        "values_needed": needed,
        "values_in_hints": found,
        "value_coverage": round(found / needed, 4) if needed else None,
        "questions_fully_covered": round(full / len(examples), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+")
    args = p.parse_args()
    linker = Linker(db_path=ROOT / "data" / "kirana.sqlite")
    print(json.dumps({f: coverage(load_jsonl(f), linker) for f in args.files}, indent=2))


if __name__ == "__main__":
    main()
