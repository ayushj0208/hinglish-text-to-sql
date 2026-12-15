"""Score predicted SQL by execution accuracy and write per-example records."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .execution import execution_match
from .kirana import REFERENCE_DATE
from .linker import Linker
from .prompt import extract_sql, schema_text


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_db(db_dir: Path, db_id: str) -> Path:
    for candidate in (db_dir / f"{db_id}.sqlite", db_dir / db_id / f"{db_id}.sqlite"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no database for {db_id} under {db_dir}")


_LITERAL = re.compile(r"'(?:[^']|'')*'|\b\d+(?:\.\d+)?\b")


def skeleton(sql: str) -> str:
    """The query with every literal replaced, for spotting value-only errors."""
    text = _LITERAL.sub("?", sql)
    return " ".join(text.lower().split())


@dataclass
class Record:
    id: str
    db_id: str
    question: str
    gold_sql: str
    raw_output: str
    pred_sql: str
    valid: bool
    correct: bool
    value_only_error: bool
    error: str | None
    group: str | None = None
    template_id: str | None = None
    hints: list[str] = field(default_factory=list)


class Context:
    """Per-database schema text and value hints, cached."""

    def __init__(self, db_dir: Path, sample_rows: int = 3, use_hints: bool = False):
        self.db_dir = db_dir
        self.sample_rows = sample_rows
        self.use_hints = use_hints
        self._schemas: dict[str, str] = {}
        self._linkers: dict[str, Linker] = {}

    def db_path(self, db_id: str) -> Path:
        return resolve_db(self.db_dir, db_id)

    def schema(self, db_id: str) -> str:
        if db_id not in self._schemas:
            self._schemas[db_id] = schema_text(self.db_path(db_id), self.sample_rows)
        return self._schemas[db_id]

    def today(self, db_id: str) -> str | None:
        return REFERENCE_DATE.isoformat() if db_id == "kirana" else None

    def hints(self, db_id: str, question: str) -> list[str]:
        # The alias table is written for the kirana schema, so hints are only
        # produced for that database.
        if not self.use_hints or db_id != "kirana":
            return []
        if db_id not in self._linkers:
            self._linkers[db_id] = Linker(db_path=self.db_path(db_id))
        return self._linkers[db_id].hints(question)


def evaluate(examples: list[dict], predictor, ctx: Context, progress: bool = True) -> list[Record]:
    records = []
    start = time.monotonic()
    for i, ex in enumerate(examples, 1):
        db_id = ex["db_id"]
        hints = ctx.hints(db_id, ex["question"])
        raw = predictor.predict(
            question=ex["question"],
            db_id=db_id,
            schema=ctx.schema(db_id),
            today=ctx.today(db_id),
            hints=hints,
        )
        pred = extract_sql(raw)
        ok, gold_res, pred_res = execution_match(ctx.db_path(db_id), ex["sql"], pred)
        value_only = bool(pred_res.ok and not ok and skeleton(pred) == skeleton(ex["sql"]))
        records.append(
            Record(
                id=ex.get("id", str(i)),
                db_id=db_id,
                question=ex["question"],
                gold_sql=ex["sql"],
                raw_output=raw,
                pred_sql=pred,
                valid=pred_res.ok,
                correct=ok,
                value_only_error=value_only,
                error=pred_res.error,
                group=ex.get("group"),
                template_id=ex.get("template_id"),
                hints=hints,
            )
        )
        if progress and (i % 20 == 0 or i == len(examples)):
            acc = sum(r.correct for r in records) / len(records)
            print(f"  {i}/{len(examples)} EX so far {acc:.3f} ({time.monotonic() - start:.0f}s)", flush=True)
    return records


def summarize(records: list[Record]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    wrong = [r for r in records if not r.correct]
    summary = {
        "n": n,
        "execution_accuracy": round(sum(r.correct for r in records) / n, 4),
        "valid_sql_rate": round(sum(r.valid for r in records) / n, 4),
        "wrong": len(wrong),
        "value_only_errors": sum(r.value_only_error for r in records),
    }
    by_group: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        if r.group:
            by_group[r.group].append(r)
    if by_group:
        summary["by_group"] = {
            g: {"n": len(rs), "execution_accuracy": round(sum(r.correct for r in rs) / len(rs), 4)}
            for g, rs in sorted(by_group.items())
        }
    return summary


def write_records(records: list[Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
