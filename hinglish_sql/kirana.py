"""Build the kirana (small Indian grocery shop) SQLite database.

The data is synthetic and generated from a fixed seed, so every build
produces the same file. Bills run from 2026-06-01 to REFERENCE_DATE, and
questions that say "aaj", "kal" or "pichle mahine" are resolved against
REFERENCE_DATE.
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
import sqlite3
from pathlib import Path

REFERENCE_DATE = dt.date(2026, 11, 30)
START_DATE = dt.date(2026, 6, 1)
SEED = 20261215

SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    area TEXT NOT NULL,
    phone TEXT NOT NULL,
    joined_on TEXT NOT NULL
);
CREATE TABLE suppliers (
    supplier_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    phone TEXT NOT NULL
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit TEXT NOT NULL,
    price REAL NOT NULL,
    stock_qty INTEGER NOT NULL,
    supplier_id INTEGER NOT NULL REFERENCES suppliers(supplier_id)
);
CREATE TABLE bills (
    bill_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    bill_date TEXT NOT NULL,
    payment_mode TEXT NOT NULL CHECK (payment_mode IN ('cash', 'upi', 'card', 'udhaar')),
    total_amount REAL NOT NULL
);
CREATE TABLE bill_items (
    bill_id INTEGER NOT NULL REFERENCES bills(bill_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    PRIMARY KEY (bill_id, product_id)
);
CREATE TABLE udhaar (
    entry_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    entry_date TEXT NOT NULL,
    amount REAL NOT NULL,
    entry_type TEXT NOT NULL CHECK (entry_type IN ('given', 'repaid'))
);
"""

CITIES = {
    "Delhi": ["Karol Bagh", "Lajpat Nagar", "Rohini", "Dwarka"],
    "Mumbai": ["Andheri", "Dadar", "Borivali", "Chembur"],
    "Kolkata": ["Salt Lake", "Howrah", "Behala"],
    "Chennai": ["T Nagar", "Adyar", "Velachery"],
    "Bengaluru": ["Jayanagar", "Whitefield", "Indiranagar"],
    "Pune": ["Kothrud", "Hadapsar", "Baner"],
    "Jaipur": ["Malviya Nagar", "Vaishali Nagar", "Mansarovar"],
    "Lucknow": ["Gomti Nagar", "Aliganj", "Hazratganj"],
    "Indore": ["Vijay Nagar", "Palasia", "Rajwada"],
    "Hyderabad": ["Ameerpet", "Kukatpally", "Banjara Hills"],
}
CITY_WEIGHTS = [20, 16, 8, 7, 9, 8, 8, 8, 9, 7]

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Rohan", "Kabir", "Arjun", "Ishaan", "Rahul",
    "Amit", "Suresh", "Ramesh", "Vikas", "Manoj", "Sanjay", "Deepak", "Imran",
    "Farhan", "Harpreet", "Gurpreet", "Anil", "Priya", "Ananya", "Diya", "Kavya",
    "Neha", "Pooja", "Sunita", "Meena", "Rekha", "Asha", "Fatima", "Ayesha",
    "Simran", "Lakshmi", "Divya", "Shreya", "Nisha", "Geeta", "Kiran", "Rani",
]
LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Agarwal", "Jain", "Singh", "Yadav", "Patel",
    "Shah", "Mehta", "Iyer", "Nair", "Reddy", "Rao", "Das", "Banerjee",
    "Mukherjee", "Khan", "Qureshi", "Kaur", "Gill", "Joshi", "Kulkarni", "Desai",
    "Pandey", "Mishra", "Tiwari", "Chauhan", "Malhotra", "Kapoor",
]

SUPPLIERS = [
    ("Shree Ganesh Traders", "Delhi"),
    ("Annapurna Wholesale", "Indore"),
    ("Gokul Dairy Distributors", "Mumbai"),
    ("Hari Om Agencies", "Jaipur"),
    ("Kisan Fresh Mandi", "Pune"),
    ("Sagar Enterprises", "Kolkata"),
    ("Lakshmi Stores Supply", "Chennai"),
    ("Royal FMCG Distributors", "Lucknow"),
]

# name, category, unit, price, supplier index
PRODUCTS = [
    ("Wheat Flour", "Grocery", "kg", 42.0, 1),
    ("Basmati Rice", "Grocery", "kg", 95.0, 1),
    ("Sona Masoori Rice", "Grocery", "kg", 62.0, 6),
    ("Toor Dal", "Grocery", "kg", 145.0, 1),
    ("Moong Dal", "Grocery", "kg", 120.0, 3),
    ("Sugar", "Grocery", "kg", 46.0, 0),
    ("Salt", "Grocery", "kg", 24.0, 0),
    ("Turmeric Powder", "Grocery", "packet", 38.0, 3),
    ("Red Chilli Powder", "Grocery", "packet", 45.0, 3),
    ("Mustard Oil", "Grocery", "litre", 165.0, 5),
    ("Groundnut Oil", "Grocery", "litre", 190.0, 6),
    ("Tea", "Grocery", "packet", 135.0, 7),
    ("Milk", "Dairy", "litre", 58.0, 2),
    ("Curd", "Dairy", "packet", 35.0, 2),
    ("Paneer", "Dairy", "packet", 90.0, 2),
    ("Butter", "Dairy", "packet", 56.0, 2),
    ("Ghee", "Dairy", "litre", 620.0, 2),
    ("Eggs", "Dairy", "dozen", 84.0, 4),
    ("Onion", "Vegetables", "kg", 38.0, 4),
    ("Potato", "Vegetables", "kg", 30.0, 4),
    ("Tomato", "Vegetables", "kg", 40.0, 4),
    ("Bread", "Snacks", "packet", 45.0, 7),
    ("Biscuits", "Snacks", "packet", 30.0, 7),
    ("Namkeen", "Snacks", "packet", 55.0, 1),
    ("Instant Noodles", "Snacks", "packet", 14.0, 7),
    ("Bath Soap", "Personal Care", "piece", 40.0, 7),
    ("Shampoo", "Personal Care", "bottle", 120.0, 7),
    ("Toothpaste", "Personal Care", "piece", 95.0, 0),
    ("Detergent Powder", "Household", "kg", 110.0, 0),
    ("Dishwash Bar", "Household", "piece", 25.0, 5),
]

PAYMENT_MODES = ["cash", "upi", "card", "udhaar"]
PAYMENT_WEIGHTS = [35, 40, 10, 15]


def _phone(rng: random.Random) -> str:
    return "9" + "".join(str(rng.randint(0, 9)) for _ in range(9))


def build(path: str | Path) -> Path:
    """Write the database to path, replacing any existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = random.Random(SEED)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    city_names = list(CITIES)
    customers = []
    used_names = set()
    for cid in range(1, 121):
        while True:
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            if name not in used_names:
                used_names.add(name)
                break
        city = rng.choices(city_names, weights=CITY_WEIGHTS)[0]
        area = rng.choice(CITIES[city])
        joined = dt.date(2025, 1, 1) + dt.timedelta(days=rng.randint(0, 600))
        customers.append((cid, name, city, area, _phone(rng), joined.isoformat()))
    con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)", customers)

    con.executemany(
        "INSERT INTO suppliers VALUES (?, ?, ?, ?)",
        [(i + 1, n, c, _phone(rng)) for i, (n, c) in enumerate(SUPPLIERS)],
    )

    products = []
    for pid, (name, cat, unit, price, sup) in enumerate(PRODUCTS, start=1):
        stock = rng.choice([0, 3, 5, 8]) if rng.random() < 0.2 else rng.randint(10, 200)
        products.append((pid, name, cat, unit, price, stock, sup + 1))
    con.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", products)

    # Some customers shop often, most shop occasionally.
    activity = [rng.choice([1, 1, 2, 3, 6]) for _ in customers]
    bills = []
    items = []
    bill_id = 0
    day = START_DATE
    while day <= REFERENCE_DATE:
        n_bills = rng.randint(10, 20) + (6 if day.weekday() >= 5 else 0)
        for _ in range(n_bills):
            bill_id += 1
            cust = rng.choices(customers, weights=activity)[0]
            mode = rng.choices(PAYMENT_MODES, weights=PAYMENT_WEIGHTS)[0]
            chosen = rng.sample(products, rng.randint(1, 5))
            total = 0.0
            for p in chosen:
                qty = rng.randint(1, 4)
                items.append((bill_id, p[0], qty, p[4]))
                total += qty * p[4]
            bills.append((bill_id, cust[0], day.isoformat(), mode, round(total, 2)))
        day += dt.timedelta(days=1)
    con.executemany("INSERT INTO bills VALUES (?, ?, ?, ?, ?)", bills)
    con.executemany("INSERT INTO bill_items VALUES (?, ?, ?, ?)", items)

    # The udhaar ledger: every udhaar bill is credit given, and some of it
    # is repaid later.
    entries = []
    entry_id = 0
    for b in bills:
        if b[3] != "udhaar":
            continue
        entry_id += 1
        entries.append((entry_id, b[1], b[2], b[4], "given"))
        if rng.random() < 0.7:
            paid_on = dt.date.fromisoformat(b[2]) + dt.timedelta(days=rng.randint(3, 40))
            if paid_on <= REFERENCE_DATE:
                entry_id += 1
                share = rng.choice([0.5, 1.0, 1.0])
                entries.append((entry_id, b[1], paid_on.isoformat(), round(b[4] * share, 2), "repaid"))
    entries.sort(key=lambda e: (e[2], e[0]))
    entries = [(i + 1, *e[1:]) for i, e in enumerate(entries)]
    con.executemany("INSERT INTO udhaar VALUES (?, ?, ?, ?, ?)", entries)

    con.commit()
    con.close()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/kirana.sqlite")
    args = parser.parse_args()
    out = build(args.out)
    con = sqlite3.connect(out)
    for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"):
        (n,) = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        print(f"{table}: {n} rows")
    con.close()


if __name__ == "__main__":
    main()
