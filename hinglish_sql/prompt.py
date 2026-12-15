"""The one prompt format used for training, evaluation and the web demo.

web/src/lib/prompt.js builds the same text; web/test/crosslang.test.js checks
it against fixtures written by scripts/make_web_fixtures.py.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

SYSTEM_PROMPT = (
    "You translate questions about a database into SQLite queries. "
    "Questions may be in English, Hindi written in Latin script, or a mix of both (Hinglish). "
    "Reply with exactly one SQL query and nothing else."
)

MAX_CELL_CHARS = 40


def _cell(text: str | None) -> str:
    if text is None:
        return "NULL"
    text = text.replace("\n", " ")
    if len(text) > MAX_CELL_CHARS:
        text = text[: MAX_CELL_CHARS - 3] + "..."
    return text


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sample_rows_sql(table: str, columns: list[str], n: int) -> str:
    """SQLite turns every cell into text itself, so Python and the browser
    (sql.js) print numbers the same way ("42.0", not "42")."""
    cells = ", ".join(
        f"CASE typeof({_quote(c)}) WHEN 'blob' THEN '<blob>' ELSE CAST({_quote(c)} AS TEXT) END"
        for c in columns
    )
    return f"SELECT {cells} FROM {_quote(table)} LIMIT {int(n)}"


def schema_text(db_path: str | Path, sample_rows: int = 3) -> str:
    """CREATE TABLE statements, each followed by a few example rows."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
        parts = []
        for name, sql in tables:
            parts.append(sql.strip() + ";")
            if sample_rows <= 0:
                continue
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({_quote(name)})")]
            rows = con.execute(sample_rows_sql(name, cols, sample_rows)).fetchall()
            if not rows:
                continue
            lines = [f"/* {len(rows)} example rows from {name}:", " | ".join(cols)]
            lines += [" | ".join(_cell(v) for v in row) for row in rows]
            lines.append("*/")
            parts.append("\n".join(lines))
        return "\n".join(parts)
    finally:
        con.close()


def user_message(schema: str, question: str, today: str | None = None, hints: list[str] | None = None) -> str:
    parts = ["### Database schema", schema]
    if today:
        parts += ["", f"### Today's date: {today}"]
    if hints:
        parts += ["", "### Value hints", *hints]
    parts += ["", "### Question", question.strip()]
    return "\n".join(parts)


def build_messages(schema: str, question: str, today: str | None = None, hints: list[str] | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message(schema, question, today, hints)},
    ]


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str:
    """Pull the SQL query out of a model reply."""
    match = _FENCE.search(text)
    if match:
        text = match.group(1)
    elif "```" in text:
        # An unclosed fence, as when generation stops at the token limit.
        text = re.sub(r"```(?:sql|sqlite)?", "", text, flags=re.IGNORECASE)
    text = text.strip()
    text = re.sub(r"^(?:sql|sqlite|query|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    statement = text.split(";")[0].strip()
    return " ".join(statement.split())
