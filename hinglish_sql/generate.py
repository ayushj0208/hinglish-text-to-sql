"""Turn the kirana question templates into question and SQL pairs.

Each template has a few Hinglish phrasings and one SQL pattern. Slots such
as {city} get a Hinglish surface form in the question ("Dilli") and the
database value in the SQL ('Delhi'). Every gold query is run against the
database, and pairs whose query fails or returns nothing are dropped and
logged.

The split is by template, not by pair: test templates never appear in
training, so the test set measures whether a model handles question shapes
it has not seen, not whether it memorised the templates.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path

from .execution import execute, limit_is_ambiguous
from .kirana import REFERENCE_DATE
from .linker import Linker

SEED = 7
PAIRS_PER_TEMPLATE = 11
MAX_ATTEMPTS = 60

CITY_SURFACES = {
    "Delhi": ["Delhi", "Dilli", "delhi", "dilli"],
    "Mumbai": ["Mumbai", "Bombay", "Bambai", "mumbai"],
    "Kolkata": ["Kolkata", "Calcutta", "kolkata"],
    "Chennai": ["Chennai", "Madras", "chennai"],
    "Bengaluru": ["Bengaluru", "Bangalore", "Banglore", "bangalore"],
    "Pune": ["Pune", "Poona", "pune"],
    "Jaipur": ["Jaipur", "jaipur", "Pink City"],
    "Lucknow": ["Lucknow", "Lakhnau", "lucknow"],
    "Indore": ["Indore", "indore"],
    "Hyderabad": ["Hyderabad", "Hyd", "hyderabad"],
}

PRODUCT_SURFACES = {
    "Wheat Flour": ["aata", "atta", "gehun ka aata", "wheat flour"],
    "Basmati Rice": ["basmati chawal", "basmati rice", "Basmati"],
    "Sona Masoori Rice": ["sona masoori chawal", "Sona Masoori rice", "sona masoori"],
    "Toor Dal": ["toor dal", "arhar dal", "tuar dal", "toor daal"],
    "Moong Dal": ["moong dal", "moong ki daal", "moong daal"],
    "Sugar": ["cheeni", "chini", "shakkar", "sugar"],
    "Salt": ["namak", "salt"],
    "Turmeric Powder": ["haldi", "haldi powder", "turmeric powder"],
    "Red Chilli Powder": ["lal mirch", "lal mirch powder", "red chilli powder"],
    "Mustard Oil": ["sarson ka tel", "sarson tel", "mustard oil"],
    "Groundnut Oil": ["moongfali ka tel", "groundnut oil", "mungfali tel"],
    "Tea": ["chai patti", "chai ki patti", "tea"],
    "Milk": ["doodh", "dudh", "milk"],
    "Curd": ["dahi", "curd"],
    "Paneer": ["paneer"],
    "Butter": ["makkhan", "butter", "makhan"],
    "Ghee": ["ghee", "desi ghee"],
    "Eggs": ["ande", "anda", "eggs"],
    "Onion": ["pyaz", "pyaaz", "kanda", "onion"],
    "Potato": ["aloo", "aalu", "potato"],
    "Tomato": ["tamatar", "tomato"],
    "Bread": ["bread", "double roti", "pav"],
    "Biscuits": ["biscuit", "biscuits", "biskut"],
    "Namkeen": ["namkeen", "bhujia"],
    "Instant Noodles": ["noodles", "maggi", "instant noodles"],
    "Bath Soap": ["sabun", "nahane ka sabun", "bath soap"],
    "Shampoo": ["shampoo", "shampu"],
    "Toothpaste": ["toothpaste", "manjan"],
    "Detergent Powder": ["detergent", "kapde dhone ka powder", "surf"],
    "Dishwash Bar": ["bartan wala sabun", "dishwash bar", "bartan sabun"],
}

CATEGORY_SURFACES = {
    "Grocery": ["grocery", "kirana", "rashan"],
    "Dairy": ["dairy", "Dairy"],
    "Vegetables": ["sabzi", "sabziyan", "vegetables"],
    "Snacks": ["snacks", "nashte ka saman"],
    "Personal Care": ["personal care", "nahane dhone ka saman"],
    "Household": ["household", "ghar ka saman", "safai ka saman"],
}

MODE_SURFACES = {
    "cash": ["cash", "nakad", "Cash"],
    "upi": ["UPI", "upi", "GPay", "PhonePe", "online payment"],
    "card": ["card", "debit card"],
    "udhaar": ["udhaar", "khata", "udhar"],
}

N_SURFACES = {3: ["3", "teen"], 5: ["5", "paanch"], 10: ["10", "das"]}
STOCK_N = {5: ["5", "paanch"], 10: ["10", "das"], 20: ["20", "bees"]}
PRICE_SURFACES = {50: ["50", "pachaas"], 100: ["100", "sau"], 150: ["150"], 200: ["200", "do sau"]}
PRICE_RANGES = [(30, 60), (40, 100), (50, 150), (100, 200)]
AMOUNT_SURFACES = {
    500: ["500", "paanch sau"],
    1000: ["1000", "1,000", "ek hazaar", "1 hazaar"],
    1500: ["1500", "1,500"],
    2000: ["2000", "do hazaar", "2 hazaar"],
}
BIG_AMOUNT_SURFACES = {
    15000: ["15000", "15 hazaar", "15,000"],
    20000: ["20000", "20 hazaar", "bees hazaar"],
    25000: ["25000", "25 hazaar"],
    30000: ["30 hazaar", "tees hazaar", "30000"],
}

MONTH_SURFACES = {
    6: ["June", "june", "joon"],
    7: ["July", "julai", "july"],
    8: ["August", "agast", "Aug"],
    9: ["September", "sitambar", "Sept"],
    10: ["October", "aktubar", "Oct"],
    11: ["November", "navambar", "Nov"],
}

# Relative periods, written as they would start a question.
RELATIVE_PERIODS = [
    "aaj", "kal", "parso", "is hafte", "pichle hafte", "is mahine",
    "pichle mahine", "pichle 7 din mein", "pichle 30 din mein", "pichle das din mein",
]

SPELLING_VARIANTS = {
    "kitna": ["kitnaa"],
    "kitne": ["kitney", "kitni"],
    "hai": ["h", "he"],
    "kaun": ["kon"],
    "kaunsa": ["konsa", "kaun sa"],
    "kaunse": ["konse", "kaun se"],
    "zyada": ["jyada", "zada", "zyaada"],
    "sabse": ["sbse", "sab se"],
    "mein": ["me", "mai", "main"],
    "batao": ["btao", "bataao", "bata do"],
    "kya": ["kyaa", "kia"],
    "nahi": ["nhi", "nahin"],
    "kiya": ["kia"],
    "hua": ["huwa"],
    "hui": ["huyi", "hue"],
}


class SlotFiller:
    def __init__(self, db_path: Path, rng: random.Random):
        self.rng = rng
        self.ref = REFERENCE_DATE
        con = sqlite3.connect(db_path)
        q = lambda sql: [r[0] for r in con.execute(sql)]
        self.areas = q("SELECT DISTINCT area FROM customers ORDER BY area")
        self.customers = q("SELECT DISTINCT c.name FROM customers c JOIN bills b ON c.customer_id = b.customer_id ORDER BY c.name")
        self.debtors = q("SELECT DISTINCT c.name FROM customers c JOIN udhaar u ON c.customer_id = u.customer_id ORDER BY c.name")
        self.suppliers = q("SELECT name FROM suppliers ORDER BY name")
        self.sup_cities = q("SELECT DISTINCT city FROM suppliers ORDER BY city")
        self.max_bill = q("SELECT MAX(bill_id) FROM bills")[0]
        con.close()

    def _pick(self, mapping):
        key = self.rng.choice(sorted(mapping))
        return key, self.rng.choice(mapping[key])

    def _period(self, linker: Linker) -> tuple[str, str, str]:
        if self.rng.random() < 0.55:
            surface = self.rng.choice(RELATIVE_PERIODS)
        else:
            month = self.rng.choice(sorted(MONTH_SURFACES))
            name = self.rng.choice(MONTH_SURFACES[month])
            surface = self.rng.choice([f"{name} mein", f"{name} ke mahine mein", f"{name} month mein"])
        dates = [l for l in linker.link(surface) if l.kind == "date"]
        assert len(dates) == 1, surface
        return surface, dates[0].value, dates[0].end

    def _day(self) -> tuple[str, str]:
        roll = self.rng.random()
        if roll < 0.45:
            offset, surface = self.rng.choice([(0, "aaj"), (1, "kal"), (2, "parso")])
            return surface, (self.ref - dt.timedelta(days=offset)).isoformat()
        day = self.ref - dt.timedelta(days=self.rng.randint(3, 150))
        month = self.rng.choice(MONTH_SURFACES[day.month])
        return f"{day.day} {month} ko", day.isoformat()

    def fill(self, slots: set[str], linker: Linker) -> tuple[dict, dict]:
        """Return (question values, sql values) for the slots of one template."""
        qv: dict[str, str] = {}
        sv: dict[str, str] = {}
        rng = self.rng
        for slot in sorted(slots):
            if slot == "city":
                v, s = self._pick(CITY_SURFACES)
            elif slot == "sup_city":
                v = rng.choice(self.sup_cities)
                s = rng.choice(CITY_SURFACES[v])
            elif slot == "area":
                v = rng.choice(self.areas)
                s = v if rng.random() < 0.6 else v.lower()
            elif slot in ("product", "product2"):
                continue
            elif slot == "category":
                v, s = self._pick(CATEGORY_SURFACES)
            elif slot == "mode":
                v, s = self._pick(MODE_SURFACES)
            elif slot == "mode_paid":
                v, s = self._pick({k: MODE_SURFACES[k] for k in ("cash", "upi", "card")})
            elif slot == "n":
                v, s = self._pick(N_SURFACES)
            elif slot == "stock_n":
                v, s = self._pick(STOCK_N)
            elif slot == "price":
                v, s = self._pick(PRICE_SURFACES)
            elif slot in ("price_lo", "price_hi"):
                if "price_lo" not in sv:
                    lo, hi = rng.choice(PRICE_RANGES)
                    sv["price_lo"], qv["price_lo"] = str(lo), str(lo)
                    sv["price_hi"], qv["price_hi"] = str(hi), str(hi)
                continue
            elif slot == "amount":
                v, s = self._pick(AMOUNT_SURFACES)
            elif slot == "big_amount":
                v, s = self._pick(BIG_AMOUNT_SURFACES)
            elif slot in ("customer", "debtor"):
                v = rng.choice(self.customers if slot == "customer" else self.debtors)
                s = v if rng.random() < 0.7 else v.lower()
            elif slot == "supplier":
                v = rng.choice(self.suppliers)
                s = v if rng.random() < 0.7 else v.lower()
            elif slot == "period":
                s, start, end = self._period(linker)
                qv["period"] = s
                sv["start"], sv["end"] = start, end
                continue
            elif slot == "day":
                s, date = self._day()
                qv["day"] = s
                sv["date"] = date
                continue
            elif slot == "year":
                year = rng.choice([2025, 2026])
                if year == 2026:
                    s = rng.choice(["2026 mein", "is saal"])
                else:
                    s = rng.choice(["2025 mein", "pichle saal"])
                qv["year"] = s
                sv["start"], sv["end"] = f"{year}-01-01", f"{year}-12-31"
                continue
            elif slot == "bill_id":
                v = rng.randint(1, self.max_bill)
                s = str(v)
            else:
                raise KeyError(f"unknown slot {slot}")
            qv[slot] = s
            sv[slot] = str(v)
        if "product" in slots:
            names = rng.sample(sorted(PRODUCT_SURFACES), 2)
            for slot, name in zip(("product", "product2"), names):
                if slot in slots:
                    qv[slot] = rng.choice(PRODUCT_SURFACES[name])
                    sv[slot] = name
        return qv, sv


def add_noise(question: str, rng: random.Random) -> str:
    """Spelling and casing variation of the kind seen in typed Hinglish."""
    words = question.split(" ")
    out = []
    for word in words:
        core = word.rstrip("?,.")
        tail = word[len(core):]
        if core in SPELLING_VARIANTS and rng.random() < 0.25:
            core = rng.choice(SPELLING_VARIANTS[core])
        out.append(core + tail)
    text = " ".join(out)
    if rng.random() < 0.3:
        text = text.lower()
    if rng.random() < 0.25:
        text = text.rstrip("?").rstrip()
    if text and rng.random() < 0.5:
        text = text[0].upper() + text[1:]
    return text


def _slots(text: str) -> set[str]:
    return set(re.findall(r"\{(\w+)\}", text))


def template_splits(templates: list[dict]) -> dict[str, str]:
    """Stratified by group, deterministic: 2 in 10 test, 1 in 10 dev."""
    seen: Counter = Counter()
    splits = {}
    for t in templates:
        i = seen[t["group"]]
        seen[t["group"]] += 1
        if i % 10 in (2, 7):
            splits[t["id"]] = "test"
        elif i % 10 == 4:
            splits[t["id"]] = "dev"
        else:
            splits[t["id"]] = "train"
    return splits


def pair_problem(db_path: Path, sql: str) -> str | None:
    """Why a gold query is not a fair test item, or None if it is."""
    result = execute(db_path, sql)
    if not result.ok:
        return f"error: {result.error}"
    if not result.rows:
        return "empty result"
    if all(v is None for row in result.rows for v in row):
        return "null result"
    if limit_is_ambiguous(db_path, sql):
        return "tie at limit"
    return None


def generate(db_path: Path, templates_path: Path, links_path: Path, seed: int = SEED):
    rng = random.Random(seed)
    templates = [json.loads(l) for l in templates_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    linker = Linker(links_path)
    filler = SlotFiller(db_path, rng)
    splits = template_splits(templates)
    pairs, dropped = [], []
    for t in templates:
        slots = _slots(t["sql"]) | set().union(*(_slots(q) for q in t["questions"]))
        slots -= {"start", "end", "date"}
        if "start" in _slots(t["sql"]) and "year" not in slots:
            slots.add("period")
        if "date" in _slots(t["sql"]):
            slots.add("day")
        kept: dict[str, dict] = {}
        for _ in range(MAX_ATTEMPTS):
            if len(kept) >= PAIRS_PER_TEMPLATE:
                break
            qv, sv = filler.fill(slots, linker)
            question = add_noise(rng.choice(t["questions"]).format(**qv), rng)
            sql = t["sql"].format(**sv)
            if question in kept:
                continue
            reason = pair_problem(db_path, sql)
            if reason:
                dropped.append({"template_id": t["id"], "question": question, "sql": sql, "reason": reason})
                continue
            kept[question] = {
                "template_id": t["id"],
                "group": t["group"],
                "split": splits[t["id"]],
                "db_id": "kirana",
                "question": question,
                "sql": sql,
            }
        pairs.extend(kept.values())
    for i, p in enumerate(pairs):
        p["id"] = f"kirana-{i:04d}"
    return pairs, dropped, splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default="data/kirana.sqlite")
    parser.add_argument("--templates", default="data/kirana_templates.jsonl")
    parser.add_argument("--links", default="data/value_links.json")
    parser.add_argument("--out-dir", default="data/kirana")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs, dropped, splits = generate(Path(args.db), Path(args.templates), Path(args.links))
    for split in ("train", "dev", "test"):
        rows = [p for p in pairs if p["split"] == split]
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for p in rows:
                f.write(json.dumps({k: p[k] for k in ("id", "db_id", "template_id", "group", "question", "sql")}, ensure_ascii=False) + "\n")
        n_t = len({p["template_id"] for p in rows})
        print(f"{split}: {len(rows)} pairs from {n_t} templates")
    with open(out / "dropped.jsonl", "w", encoding="utf-8") as f:
        for d in dropped:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    reasons = Counter(d["reason"].split(":")[0] for d in dropped)
    print(f"dropped: {len(dropped)} {dict(reasons)}")
    short = [t for t, s in splits.items() if sum(p["template_id"] == t for p in pairs) < PAIRS_PER_TEMPLATE]
    if short:
        print("templates with fewer than", PAIRS_PER_TEMPLATE, "pairs:", ", ".join(short))


if __name__ == "__main__":
    main()
