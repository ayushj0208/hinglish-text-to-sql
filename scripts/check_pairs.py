"""Check question/SQL pairs written by hand before adding them to the data.

  python scripts/check_pairs.py data/handwritten/kirana.jsonl

Each line needs id, db_id, question and sql. A pair is reported if its SQL
fails, returns no rows or only NULLs, or depends on how ties are broken at
a LIMIT. Exits with status 1 if any pair has a problem.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hinglish_sql.evaluate import load_jsonl, resolve_db  # noqa: E402
from hinglish_sql.generate import pair_problem  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+")
    p.add_argument("--db-dir", type=Path, default=ROOT / "data")
    args = p.parse_args()

    bad = total = 0
    for path in args.files:
        seen = set()
        for ex in load_jsonl(path):
            total += 1
            missing = [k for k in ("id", "db_id", "question", "sql") if not ex.get(k)]
            if missing:
                problem = f"missing {', '.join(missing)}"
            elif ex["id"] in seen:
                problem = "duplicate id"
            else:
                problem = pair_problem(resolve_db(args.db_dir, ex["db_id"]), ex["sql"])
            seen.add(ex.get("id"))
            if problem:
                bad += 1
                print(f"{path}: {ex.get('id')}: {problem}")
    print(f"{total} pairs checked, {bad} with problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
