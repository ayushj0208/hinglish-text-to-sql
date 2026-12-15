import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from convert_hinglishdb import convert, validate  # noqa: E402
from translate_spider import check, clean_reply, sql_values, translate  # noqa: E402

EN = "How many singers are older than 30 from 'France'?"
SQL = "SELECT count(*) FROM singer WHERE age > 30 AND country = 'France'"


def test_check_keeps_a_good_translation():
    assert check(EN, SQL, "France ke kitne singers ki age 30 se zyada hai?") is None


def test_check_drop_reasons():
    assert check(EN, SQL, "") == "empty"
    assert check(EN, SQL, "France के कितने singers 30 से बड़े हैं") == "devanagari"
    assert check(EN, SQL, "How many singers from France are older than 30?") == "english"
    assert check(EN, SQL, "France ke kitne singers tees saal se bade hain?") == "number"
    assert check(EN, SQL, "Fraans ke kitne singers 30 se bade hain?") == "value"
    assert check(EN, SQL, "France ke 30 se bade singers kitne hain " * 4) == "length"


def test_value_only_checked_when_the_question_has_it():
    sql = "SELECT name FROM singer WHERE gender = 'F'"
    assert check("List the female singers.", sql, "Sabhi female singers ke naam batao") is None


def test_sql_values_and_reply_cleanup():
    assert sql_values("SELECT * FROM t WHERE a = 'O''Neil' AND b LIKE '%rock%' AND c = \"x\"") == ["O'Neil", "rock", "x"]
    assert clean_reply('Hinglish: "Kitne singers hain?"\nExplanation: ...') == "Kitne singers hain?"


def test_translate_with_a_fake_backend():
    replies = iter(["France ke kitne singers 30 se upar ke hain?", "How many concerts?"])
    rows = [
        {"db_id": "concert_singer", "question": EN, "query": SQL},
        {"db_id": "concert_singer", "question": "How many concerts are there?", "query": "SELECT count(*) FROM concert"},
    ]
    seen_styles = []

    def backend(batch):
        seen_styles.extend(m[0]["content"] for m in batch)
        return [next(replies) for _ in batch]

    results = list(translate(rows, backend, ["casual"], seed=1, batch_size=1))
    kept = [k for k, _ in results if k]
    dropped = [d for _, d in results if d]
    assert [k["question"] for k in kept] == ["France ke kitne singers 30 se upar ke hain?"]
    assert kept[0]["sql"] == SQL and kept[0]["db_id"] == "concert_singer"
    assert dropped[0]["reason"] == "english"
    assert all("Devanagari" in s for s in seen_styles)


def test_convert_hinglishdb_rows(tmp_path):
    rows = [{"db_id": "kirana", "question_hinglish": " Kitne customers hain? ", "completion": "SELECT COUNT(*) FROM customers;",
             "question_en": "How many customers?", "prompt": "..."}]
    out = convert(rows, "test")
    assert out == [{"id": "hinglishdb-test-0000", "db_id": "kirana", "question": "Kitne customers hain?",
                    "sql": "SELECT COUNT(*) FROM customers", "question_en": "How many customers?"}]
    bad = out + [{**out[0], "sql": "SELECT nope FROM customers"}, {**out[0], "db_id": "missing"}]
    kept, dropped = validate(bad, ROOT / "data")
    assert len(kept) == 1
    assert dropped == {"gold query failed": 1, "database missing": 1}
    json.dumps(kept)
