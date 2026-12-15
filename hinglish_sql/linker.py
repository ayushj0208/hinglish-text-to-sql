"""Value linking: map Hinglish words in a question to database values.

"Dilli" becomes customers.city = 'Delhi', "pichle mahine" becomes a date
range, "do hazaar" becomes 2000. The links are turned into short hint
lines that can be added to the prompt.

web/src/lib/linker.js implements the same algorithm. web/test/crosslang.test.js
checks it against fixtures written by scripts/make_web_fixtures.py, and
tests/test_crosslang.py checks that those fixtures are current.
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LINKS = Path(__file__).resolve().parent.parent / "data" / "value_links.json"

# Text columns whose values are read from the database and matched as-is.
DB_TEXT_COLUMNS = ["customers.name", "customers.area", "suppliers.name"]

MONTHS = {
    "january": 1, "janvari": 1, "jan": 1,
    "february": 2, "farvari": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "aprail": 4, "apr": 4,
    "june": 6, "joon": 6, "jun": 6,
    "july": 7, "julai": 7, "jul": 7,
    "august": 8, "agast": 8, "aug": 8,
    "september": 9, "sitambar": 9, "sept": 9, "sep": 9,
    "october": 10, "aktubar": 10, "oct": 10,
    "november": 11, "navambar": 11, "nov": 11,
    "december": 12, "disambar": 12, "dec": 12,
}
# "mai" and "may" are left out on purpose: "mai" is a common spelling of
# "mein" (in), so linking it to May would be wrong far more often than right.

RELATIVE = {
    "aaj": "today", "today": "today",
    "kal": "yesterday", "yesterday": "yesterday",
    "parso": "day_before", "parson": "day_before",
    "is hafte": "this_week", "iss hafte": "this_week", "this week": "this_week",
    "pichle hafte": "last_week", "pichhle hafte": "last_week", "last week": "last_week",
    "is mahine": "this_month", "iss mahine": "this_month", "this month": "this_month",
    "pichle mahine": "last_month", "pichhle mahine": "last_month", "last month": "last_month",
    "is saal": "this_year", "iss saal": "this_year", "this year": "this_year",
    "pichle saal": "last_year", "pichhle saal": "last_year", "last year": "last_year",
}

# Number words that are also common Hinglish words are only linked when a
# multiplier follows them ("do hazaar" yes, "batado" or "de do" no).
WEAK_NUMBER_WORDS = {"ek", "do", "che", "nau"}


@dataclass(frozen=True)
class Link:
    surface: str
    kind: str  # "value", "date" or "number"
    value: str
    columns: tuple[str, ...] = ()
    end: str = ""

    def hint(self) -> str:
        if self.kind == "value":
            return f"-- '{self.surface}' refers to the value '{self.value}' ({', '.join(self.columns)})"
        if self.kind == "date":
            if self.value == self.end:
                return f"-- '{self.surface}' means the date '{self.value}'"
            return f"-- '{self.surface}' means dates from '{self.value}' to '{self.end}'"
        return f"-- '{self.surface}' means the number {self.value}"


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _month_range(year: int, month: int) -> tuple[dt.date, dt.date]:
    last = calendar.monthrange(year, month)[1]
    return dt.date(year, month, 1), dt.date(year, month, last)


def _relative_range(kind: str, ref: dt.date) -> tuple[dt.date, dt.date]:
    if kind == "today":
        return ref, ref
    if kind == "yesterday":
        d = ref - dt.timedelta(days=1)
        return d, d
    if kind == "day_before":
        d = ref - dt.timedelta(days=2)
        return d, d
    monday = ref - dt.timedelta(days=ref.weekday())
    if kind == "this_week":
        return monday, ref
    if kind == "last_week":
        return monday - dt.timedelta(days=7), monday - dt.timedelta(days=1)
    if kind == "this_month":
        return ref.replace(day=1), ref
    if kind == "last_month":
        prev = ref.replace(day=1) - dt.timedelta(days=1)
        return _month_range(prev.year, prev.month)
    if kind == "this_year":
        return dt.date(ref.year, 1, 1), dt.date(ref.year, 12, 31)
    if kind == "last_year":
        return dt.date(ref.year - 1, 1, 1), dt.date(ref.year - 1, 12, 31)
    raise ValueError(kind)


def _month_year(month: int, ref: dt.date) -> int:
    """A month name with no year means its most recent occurrence."""
    return ref.year if month <= ref.month else ref.year - 1


class Linker:
    def __init__(self, links_path: str | Path = DEFAULT_LINKS, db_path: str | Path | None = None):
        data = json.loads(Path(links_path).read_text(encoding="utf-8"))
        self.reference_date = dt.date.fromisoformat(data["reference_date"])
        self.numbers: dict[str, int] = data["numbers"]
        self.multipliers: dict[str, int] = data["multipliers"]
        # alias (normalized) -> (canonical value, columns)
        self.aliases: dict[str, tuple[str, tuple[str, ...]]] = {}
        for entry in data["values"]:
            for alias in entry["aliases"]:
                self._add_alias(alias, entry["value"], entry["columns"])
        if db_path is not None:
            self.add_database_values(db_path)

    def _add_alias(self, alias: str, value: str, columns) -> None:
        key = normalize(alias)
        if not key:
            return
        if key in self.aliases:
            old_value, old_cols = self.aliases[key]
            if old_value == value:
                merged = tuple(dict.fromkeys([*old_cols, *columns]))
                self.aliases[key] = (value, merged)
            return
        self.aliases[key] = (value, tuple(columns))

    def add_database_values(self, db_path: str | Path) -> None:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            for col in DB_TEXT_COLUMNS:
                table, column = col.split(".")
                rows = con.execute(f"SELECT DISTINCT {column} FROM {table}").fetchall()
                for (value,) in rows:
                    if isinstance(value, str):
                        self._add_alias(value, value, [col])
        finally:
            con.close()

    def link(self, question: str) -> list[Link]:
        tokens = normalize(question).split()
        used = [False] * len(tokens)
        links: list[tuple[int, Link]] = []
        ref = self.reference_date

        def take(i: int, j: int) -> str:
            for k in range(i, j):
                used[k] = True
            return " ".join(tokens[i:j])

        def free(i: int, j: int) -> bool:
            return j <= len(tokens) and not any(used[i:j])

        # 1. "12 november", "3 oct": a single date.
        for i in range(len(tokens) - 1):
            if free(i, i + 2) and tokens[i].isdigit() and tokens[i + 1] in MONTHS:
                day, month = int(tokens[i]), MONTHS[tokens[i + 1]]
                year = _month_year(month, ref)
                if 1 <= day <= calendar.monthrange(year, month)[1]:
                    d = dt.date(year, month, day).isoformat()
                    links.append((i, Link(take(i, i + 2), "date", d, end=d)))

        # 2. "pichle 7 din", "pichle das din", "last 30 days".
        for i in range(len(tokens) - 2):
            if not free(i, i + 3):
                continue
            first, num, unit = tokens[i : i + 3]
            if first in ("pichle", "pichhle", "last") and unit in ("din", "dino", "days"):
                n = int(num) if num.isdigit() else self.numbers.get(num)
                if n:
                    start = ref - dt.timedelta(days=n - 1)
                    links.append((i, Link(take(i, i + 3), "date", start.isoformat(), end=ref.isoformat())))

        # 3. Aliases and relative dates, longest phrase first.
        phrases: dict[str, tuple] = {}
        for alias, (value, cols) in self.aliases.items():
            phrases[alias] = ("value", value, cols)
        for phrase, kind in RELATIVE.items():
            phrases[phrase] = ("relative", kind)
        for name, month in MONTHS.items():
            phrases.setdefault(name, ("month", month))
        max_len = max(len(p.split()) for p in phrases)
        for size in range(max_len, 0, -1):
            for i in range(len(tokens) - size + 1):
                if not free(i, i + size):
                    continue
                phrase = " ".join(tokens[i : i + size])
                if phrase not in phrases:
                    continue
                info = phrases[phrase]
                if info[0] == "value":
                    links.append((i, Link(take(i, i + size), "value", info[1], info[2])))
                elif info[0] == "relative":
                    start, end = _relative_range(info[1], ref)
                    links.append((i, Link(take(i, i + size), "date", start.isoformat(), end=end.isoformat())))
                else:
                    year = _month_year(info[1], ref)
                    start, end = _month_range(year, info[1])
                    links.append((i, Link(take(i, i + size), "date", start.isoformat(), end=end.isoformat())))

        # 4. Years: "2025".
        for i, tok in enumerate(tokens):
            if not used[i] and re.fullmatch(r"20\d\d", tok):
                y = int(tok)
                links.append((i, Link(take(i, i + 1), "date", f"{y}-01-01", end=f"{y}-12-31")))

        # 5. Numbers: "do hazaar", "5 hazaar", "paanch sau", "teen".
        for i, tok in enumerate(tokens):
            if used[i]:
                continue
            base = int(tok) if tok.isdigit() else self.numbers.get(tok)
            if base is None:
                continue
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if nxt in self.multipliers and not used[i + 1]:
                links.append((i, Link(take(i, i + 2), "number", str(base * self.multipliers[nxt]))))
            elif not tok.isdigit() and tok not in WEAK_NUMBER_WORDS:
                links.append((i, Link(take(i, i + 1), "number", str(base))))

        links.sort(key=lambda pair: pair[0])
        return [link for _, link in links]

    def hints(self, question: str) -> list[str]:
        return [link.hint() for link in self.link(question)]
