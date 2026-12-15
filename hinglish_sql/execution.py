"""Run SQL on SQLite and compare result sets (execution accuracy).

Two queries match when they return the same rows. Row order matters only
when the gold query has a top-level ORDER BY. Numbers are compared after
rounding to 2 decimal places, so 5 and 5.0 match and so do two ways of
writing the same average. Columns may come back in a different order,
which is the rule the Spider test-suite evaluation also uses.
"""

from __future__ import annotations

import itertools
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MAX_ROWS = 10_000
DEFAULT_TIMEOUT_S = 10.0


@dataclass
class ExecResult:
    rows: list[tuple] | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def execute(db_path: str | Path, sql: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> ExecResult:
    """Run a query read-only. Writes, timeouts and errors come back as errors."""
    if not sql or not sql.strip():
        return ExecResult(None, "empty query")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            return ExecResult(None, f"more than {MAX_ROWS} rows")
        return ExecResult([tuple(r) for r in rows])
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg:
            msg = f"timeout after {timeout_s}s"
        return ExecResult(None, msg)
    except (sqlite3.Error, sqlite3.Warning, ValueError) as exc:
        return ExecResult(None, f"{type(exc).__name__}: {exc}")
    finally:
        con.close()


def _norm(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return round(float(value), 2) + 0.0  # + 0.0 turns -0.0 into 0.0
    if isinstance(value, bytes):
        return value.hex()
    return value


def _norm_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(_norm(v) for v in row) for row in rows]


def _strip_strings(sql: str) -> str:
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def has_top_level_order_by(sql: str) -> bool:
    """True if the outermost query ends with an ORDER BY clause."""
    text = _strip_strings(sql).lower()
    depth = 0
    last_order = -1
    for match in re.finditer(r"\(|\)|\border\s+by\b", text):
        token = match.group(0)
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0:
            last_order = match.start()
    return last_order >= 0


def results_match(gold: list[tuple], pred: list[tuple], ordered: bool) -> bool:
    gold_n = _norm_rows(gold)
    pred_n = _norm_rows(pred)
    if len(gold_n) != len(pred_n):
        return False
    if not gold_n:
        return True
    width = len(gold_n[0])
    if any(len(r) != width for r in pred_n):
        return False

    def same(g, p):
        return g == p if ordered else Counter(g) == Counter(p)

    if same(gold_n, pred_n):
        return True
    if width > 6:
        return False
    for perm in itertools.permutations(range(width)):
        if perm == tuple(range(width)):
            continue
        permuted = [tuple(row[i] for i in perm) for row in pred_n]
        if same(gold_n, permuted):
            return True
    return False


def execution_match(db_path: str | Path, gold_sql: str, pred_sql: str) -> tuple[bool, ExecResult, ExecResult]:
    gold = execute(db_path, gold_sql)
    if not gold.ok:
        raise ValueError(f"gold query failed: {gold.error}: {gold_sql}")
    pred = execute(db_path, pred_sql)
    if not pred.ok:
        return False, gold, pred
    return results_match(gold.rows, pred.rows, has_top_level_order_by(gold_sql)), gold, pred


_TRAILING_LIMIT = re.compile(r"\s+LIMIT\s+\d+\s*$", re.IGNORECASE)


def limit_is_ambiguous(db_path: str | Path, sql: str) -> bool:
    """True if ties at an ORDER BY ... LIMIT boundary make the answer arbitrary.

    The query is run twice with opposite tie-breaks on the first output
    column. If the two runs disagree, more than one answer is correct and
    the pair is not a fair test item.
    """
    match = _TRAILING_LIMIT.search(sql)
    if not match or not has_top_level_order_by(sql):
        return False
    head, limit = sql[: match.start()], sql[match.start():]
    a = execute(db_path, f"{head}, 1 ASC{limit}")
    b = execute(db_path, f"{head}, 1 DESC{limit}")
    if not (a.ok and b.ok):
        return False
    return Counter(_norm_rows(a.rows)) != Counter(_norm_rows(b.rows))
