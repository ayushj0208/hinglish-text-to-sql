import json
import sqlite3
from pathlib import Path

import pytest

from hinglish_sql import kirana
from hinglish_sql.evaluate import Context, evaluate, skeleton, summarize
from hinglish_sql.execution import execute, has_top_level_order_by, limit_is_ambiguous, results_match
from hinglish_sql.generate import generate, template_splits
from hinglish_sql.linker import Linker
from hinglish_sql.predictors import GoldPredictor, RetrievalPredictor
from hinglish_sql.prompt import build_messages, extract_sql, schema_text

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


@pytest.fixture(scope="session")
def db(tmp_path_factory):
    return kirana.build(tmp_path_factory.mktemp("db") / "kirana.sqlite")


@pytest.fixture(scope="session")
def linker(db):
    return Linker(DATA / "value_links.json", db_path=db)


def test_build_is_deterministic(db, tmp_path):
    other = kirana.build(tmp_path / "again.sqlite")
    assert db.read_bytes() == other.read_bytes()


def test_committed_database_matches_builder(db):
    assert (DATA / "kirana.sqlite").read_bytes() == db.read_bytes()


def test_database_covers_reference_period(db):
    con = sqlite3.connect(db)
    lo, hi = con.execute("SELECT MIN(bill_date), MAX(bill_date) FROM bills").fetchone()
    assert lo == kirana.START_DATE.isoformat()
    assert hi == kirana.REFERENCE_DATE.isoformat()
    (mismatch,) = con.execute(
        "SELECT COUNT(*) FROM bills b WHERE ABS(b.total_amount - "
        "(SELECT SUM(quantity * unit_price) FROM bill_items WHERE bill_id = b.bill_id)) > 0.01"
    ).fetchone()
    assert mismatch == 0


@pytest.mark.parametrize(
    "question, expected",
    [
        ("pichle mahine Dilli wale customers", ["'pichle mahine' means dates from '2026-10-01' to '2026-10-31'", "'dilli' refers to the value 'Delhi'"]),
        ("kal kitne bill bane", ["'kal' means the date '2026-11-29'"]),
        ("do hazaar se zyada", ["'do hazaar' means the number 2000"]),
        ("12 November ko", ["'12 november' means the date '2026-11-12'"]),
        ("pichle 7 din mein", ["'pichle 7 din' means dates from '2026-11-24' to '2026-11-30'"]),
        ("aktubar mein namak", ["'aktubar' means dates from '2026-10-01'", "'namak' refers to the value 'Salt'"]),
        ("Salt Lake area", ["'salt lake' refers to the value 'Salt Lake' (customers.area)"]),
        ("khata pe kitne", ["'khata' refers to the value 'udhaar' (bills.payment_mode)"]),
    ],
)
def test_linker_hints(linker, question, expected):
    hints = linker.hints(question)
    for fragment in expected:
        assert any(fragment in h for h in hints), (fragment, hints)


def test_linker_ignores_weak_number_words(linker):
    assert linker.hints("mujhe bata do ek bhi nahi bika") == []


def test_linker_does_not_read_mai_as_may(linker):
    assert linker.hints("is mahine mai kitna") == ["-- 'is mahine' means dates from '2026-11-01' to '2026-11-30'"]


def test_execute_rejects_writes_and_reports_errors(db):
    assert execute(db, "DELETE FROM bills").error
    assert execute(db, "SELECT nope FROM bills").error
    assert execute(db, "").error


def test_execute_times_out(db):
    slow = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"
    res = execute(db, slow, timeout_s=0.2)
    assert res.error and "timeout" in res.error


def test_results_match_rules():
    assert results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=False)
    assert not results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=True)
    assert results_match([(5,)], [(5.0,)], ordered=False)
    assert results_match([(1 / 3,)], [(0.333333,)], ordered=False)
    assert results_match([("a", 1)], [(1, "a")], ordered=False)
    assert not results_match([(1,), (1,)], [(1,)], ordered=False)
    assert not results_match([(1,)], [(1, 2)], ordered=False)
    assert results_match([], [], ordered=False)


def test_order_by_detection():
    assert has_top_level_order_by("SELECT a FROM t ORDER BY a")
    assert not has_top_level_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3)")
    assert not has_top_level_order_by("SELECT a FROM t WHERE b = 'order by'")


def test_limit_ambiguity(db):
    # Several products share stock 0 or small values, so "lowest stock" with
    # LIMIT 1 has ties; the most expensive product does not.
    assert limit_is_ambiguous(db, "SELECT name FROM products ORDER BY category LIMIT 1")
    assert not limit_is_ambiguous(db, "SELECT name FROM products ORDER BY price DESC LIMIT 1")


@pytest.mark.parametrize(
    "raw, sql",
    [
        ("SELECT 1;", "SELECT 1"),
        ("```sql\nSELECT a\nFROM t;\n```\nThis query...", "SELECT a FROM t"),
        ("SQL: SELECT 2", "SELECT 2"),
        ("```sql\nSELECT a FROM t WHERE", "SELECT a FROM t WHERE"),
    ],
)
def test_extract_sql(raw, sql):
    assert extract_sql(raw) == sql


def test_prompt_contains_schema_rows_date_and_hints(db):
    schema = schema_text(db)
    assert "CREATE TABLE customers" in schema
    assert "/* 3 example rows from bills:" in schema
    msgs = build_messages(schema, "kal kitne bill?", today="2026-11-30", hints=["-- h"])
    user = msgs[1]["content"]
    assert user.index("### Database schema") < user.index("### Today's date: 2026-11-30") < user.index("### Value hints") < user.index("### Question")
    assert user.endswith("kal kitne bill?")


def test_generated_pairs_are_valid_and_split_by_template(db):
    pairs, dropped, splits = generate(db, DATA / "kirana_templates.jsonl", DATA / "value_links.json")
    by_split = {}
    for p in pairs:
        by_split.setdefault(p["split"], set()).add(p["template_id"])
        res = execute(db, p["sql"])
        assert res.ok and res.rows, p
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["train"].isdisjoint(by_split["dev"])
    assert by_split["dev"].isdisjoint(by_split["test"])
    assert len({(p["question"]) for p in pairs}) == len(pairs)
    assert all(d["reason"] for d in dropped)


def test_committed_splits_match_generator(db):
    pairs, _, _ = generate(db, DATA / "kirana_templates.jsonl", DATA / "value_links.json")
    for split in ("train", "dev", "test"):
        committed = [json.loads(l) for l in open(DATA / "kirana" / f"{split}.jsonl", encoding="utf-8")]
        fresh = [p for p in pairs if p["split"] == split]
        assert [c["question"] for c in committed] == [f["question"] for f in fresh]
        assert [c["sql"] for c in committed] == [f["sql"] for f in fresh]


def test_split_is_stratified():
    templates = [{"id": f"t{i}", "group": "g"} for i in range(20)]
    splits = template_splits(templates)
    assert sum(v == "test" for v in splits.values()) == 4
    assert sum(v == "dev" for v in splits.values()) == 2


def test_gold_predictor_scores_100(db):
    rows = [json.loads(l) for l in open(DATA / "kirana" / "test.jsonl", encoding="utf-8")][:30]
    ctx = Context(db.parent)
    records = evaluate(rows, GoldPredictor(rows), ctx, progress=False)
    assert summarize(records)["execution_accuracy"] == 1.0


def test_retrieval_swaps_values(linker):
    train = [{"question": "Dilli mein kitne customers hain?", "sql": "SELECT COUNT(*) FROM customers WHERE city = 'Delhi'"}]
    pred = RetrievalPredictor(train, linker)
    assert pred.predict("Bombay mein kitne customers hain?", "kirana") == "SELECT COUNT(*) FROM customers WHERE city = 'Mumbai'"


def test_skeleton_ignores_literals():
    assert skeleton("SELECT a FROM t WHERE c = 'x' AND n > 5") == skeleton("select a from t where c = 'y' and n > 10")


def test_freeform_set_is_valid():
    for line in open(DATA / "kirana" / "freeform_claude.jsonl", encoding="utf-8"):
        ex = json.loads(line)
        res = execute(DATA / "kirana.sqlite", ex["sql"])
        assert res.ok and res.rows, ex["id"]
        assert not limit_is_ambiguous(DATA / "kirana.sqlite", ex["sql"]), ex["id"]
