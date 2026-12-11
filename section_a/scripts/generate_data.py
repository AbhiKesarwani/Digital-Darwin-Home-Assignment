"""Generate the Saathi Mart database and the 20 golden cases.

    python scripts/generate_data.py [--seed N] [--out-dir DIR]

Writes saathi_mart.db, cases.jsonl and expected.jsonl into DIR (default: data/).
The knowledge-base articles in DIR/docs are authored files and are not touched.
Same seed, same output.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import golden_scenarios as golden  # noqa: E402
from services.db import SCHEMA  # noqa: E402
from services.policy import (  # noqa: E402
    Claim, ClaimError, IST, Order, OrderItem, Refund, check_eligibility, compute_refund, parse_timestamp,
)

DEFAULT_SEED = 20261201
BACKGROUND_CUSTOMERS = 83  # C018..C100 (C001..C017 are scenario customers)
BACKGROUND_ORDERS = 228
BACKGROUND_REFUNDS = 100
BACKGROUND_FIRST = datetime(2026, 8, 1, tzinfo=IST)
BACKGROUND_LAST = datetime(2026, 11, 30, 20, 0, tzinfo=IST)
# No record may be later than the golden cases' as_of; refunds stop an hour before it.
HISTORY_END = parse_timestamp(golden.AS_OF) - timedelta(hours=1)

# (sku, name, perishable, unit_price_inr)
CATALOG = [
    ("MILK-1L", "Toned Milk 1L", 1, 60), ("CURD-400", "Curd 400g", 1, 55), ("PANEER-200", "Paneer 200g", 1, 90),
    ("EGGS-12", "Farm Eggs 12 pack", 1, 84), ("BREAD-BRN", "Brown Bread", 1, 45),
    ("BANANA-DZ", "Banana 1 dozen", 1, 60), ("APPLE-1KG", "Apple Shimla 1kg", 1, 120),
    ("TOMATO-1KG", "Tomato 1kg", 1, 40), ("SPINACH-BN", "Spinach Bunch", 1, 30),
    ("CORIANDER-BN", "Coriander Bunch", 1, 15), ("MUSHROOM-200", "Mushroom 200g", 1, 180),
    ("POMEGRN-1KG", "Pomegranate 1kg", 1, 150), ("CHICKEN-500", "Chicken Curry Cut 500g", 1, 260),
    ("FISH-500", "Rohu Fish 500g", 1, 320), ("GRAPES-500", "Green Grapes 500g", 1, 90),
    ("RICE-1KG", "Basmati Rice 1kg", 0, 150), ("RICE-5KG", "Rice 5kg", 0, 420), ("ATTA-5KG", "Atta 5kg", 0, 260),
    ("TOORDAL-1KG", "Toor Dal 1kg", 0, 160), ("OIL-1L", "Sunflower Oil 1L", 0, 180),
    ("TEA-250", "Tea Powder 250g", 0, 120), ("SALT-1KG", "Salt 1kg", 0, 25), ("SUGAR-1KG", "Sugar 1kg", 0, 48),
    ("BISCUIT-100", "Glucose Biscuits", 0, 30), ("POHA-500", "Poha 500g", 0, 60),
    ("DETERGENT-1KG", "Detergent Powder 1kg", 0, 210), ("LAUNDRY-2L", "Laundry Liquid 2L", 0, 399),
    ("DISHWASH-500", "Dishwash Gel 500ml", 0, 110), ("SHAMPOO-340", "Shampoo 340ml", 0, 340),
    ("TOOTHPASTE-150", "Toothpaste 150g", 0, 95), ("GREENTEA-100", "Green Tea 100g", 0, 200),
]

FIRST_NAMES = [
    "Aarav", "Aditi", "Aditya", "Akash", "Ananya", "Arjun", "Bhavna", "Chaitanya", "Deepak", "Disha", "Gauri",
    "Harsh", "Isha", "Jayesh", "Kiran", "Lata", "Manish", "Mitali", "Nikhil", "Omkar", "Pallavi", "Prashant",
    "Rahul", "Rutuja", "Sagar", "Shruti", "Siddharth", "Smita", "Suresh", "Tejas", "Uday", "Varun", "Yash",
]
LAST_NAMES = [
    "Bhide", "Chavan", "Dange", "Gokhale", "Jadhav", "Kamat", "Lokhande", "Mane", "Naik", "Phadke", "Rane",
    "Sathe", "Tilak", "Wagh", "Apte", "Bapat", "Date", "Gaikwad", "Karve", "More",
]


def money_str(value: float | Decimal) -> str:
    return f"{Decimal(str(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"


def iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def make_customers(rng: random.Random) -> list[tuple]:
    reserved = {name for _, name, _, _ in golden.CUSTOMERS}
    names = [f"{f} {l}" for f in FIRST_NAMES for l in LAST_NAMES if f"{f} {l}" not in reserved]
    rng.shuffle(names)
    customers = []
    for n in range(BACKGROUND_CUSTOMERS):
        tier = rng.choices(["standard", "silver", "gold"], weights=[55, 25, 20])[0]
        if tier == "gold":
            if rng.random() < 0.6:
                valid = f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            else:
                valid = f"2026-{rng.randint(6, 11):02d}-{rng.randint(1, 28):02d}"  # expired
        elif tier == "silver":
            valid = f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        else:
            valid = None
        customers.append((f"C{18 + n:03d}", names[n], tier, valid))
    return customers


def make_background_orders(rng: random.Random, customers: list[tuple]) -> list[dict]:
    ids = [c[0] for c in customers]
    # A few customers order a lot, which gives them richer refund history later.
    weights = [4 if n < 10 else 1 for n in range(len(ids))]
    span = int((BACKGROUND_LAST - BACKGROUND_FIRST).total_seconds())
    orders = []
    for n in range(BACKGROUND_ORDERS):
        if n < 8:
            status, delivered = "cancelled", None
        elif n < 14:
            status, delivered = rng.choice(["placed", "out_for_delivery"]), None
        else:
            status = "delivered"
        if status == "delivered":
            when = BACKGROUND_FIRST + timedelta(seconds=rng.randrange(span))
            delivered = when.replace(hour=rng.randint(8, 21), minute=rng.choice([0, 10, 25, 40, 55]), second=0,
                                     microsecond=0)
            placed = delivered
        elif status == "cancelled":
            placed = BACKGROUND_FIRST + timedelta(seconds=rng.randrange(span))
        else:
            placed = datetime(2026, 11, 30, rng.randint(19, 22), 0, tzinfo=IST)

        products = rng.sample(CATALOG, rng.choices([1, 2, 3, 4, 5], weights=[8, 25, 33, 22, 12])[0])
        items = [(sku, name, per, rng.choices([1, 2, 3, 4], weights=[55, 28, 12, 5])[0], price)
                 for sku, name, per, price in products]
        subtotal = sum(q * p for _, _, _, q, p in items)
        coupon = 0
        if rng.random() < 0.4:
            coupon = int((Decimal(subtotal) * Decimal(rng.choice([5, 10, 15, 20])) / 100).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP))
        # No free-delivery threshold is stated anywhere, so none is implied by the data.
        fee = rng.choices([0, 20, 25, 30, 40, 50], weights=[30, 10, 25, 15, 15, 5])[0]
        orders.append({
            "customer_id": rng.choices(ids, weights=weights)[0], "placed": placed,
            "delivered_at": iso(delivered) if delivered else None, "status": status,
            "coupon": coupon, "fee": fee, "items": items,
        })
    orders.sort(key=lambda o: o["placed"])
    free_ids = [f"O{n}" for n in range(1001, 1251) if f"O{n}" not in {o[0] for o in golden.ORDERS}]
    for order, order_id in zip(orders, free_ids):
        order["order_id"] = order_id
    return orders


def as_policy_order(order: dict) -> Order:
    return Order(
        order["order_id"], order["customer_id"],
        parse_timestamp(order["delivered_at"]) if order["delivered_at"] else None, order["status"],
        Decimal(order["coupon"]), Decimal(order["fee"]),
        tuple(OrderItem(s, n, bool(p), q, Decimal(pr)) for s, n, p, q, pr in order["items"]),
    )


def make_background_refunds(rng: random.Random, orders: list[dict]) -> list[tuple]:
    """Refund records that obey the rules, by construction.

    Each refund is created inside its item's window, and its amount comes from
    the engine at the creation time, so the history is never impossible.
    """
    delivered = [o for o in orders if o["status"] == "delivered"]
    counts: dict[str, int] = {}
    for o in delivered:
        counts[o["customer_id"]] = counts.get(o["customer_id"], 0) + 1
    heavy = {c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]}

    candidates = [o for o in delivered if o["customer_id"] in heavy] * 3 + delivered * 2
    rng.shuffle(candidates)
    taken: dict[str, list[Refund]] = {}
    out: list[tuple] = []
    for order in candidates:
        if len(out) >= BACKGROUND_REFUNDS:
            break
        prior = taken.setdefault(order["order_id"], [])
        if len(prior) >= 2 or (prior and rng.random() < 0.7):
            continue
        item = rng.choice(order["items"])
        sku, _, perishable, qty, _ = item
        delivered_at = parse_timestamp(order["delivered_at"])
        limit_minutes = (46 if perishable else 160) * 60
        created = delivered_at + timedelta(minutes=rng.randint(30, limit_minutes))
        if created > HISTORY_END:
            continue
        policy_order = as_policy_order(order)
        claims = [Claim(sku, rng.randint(1, qty))]
        try:
            if not check_eligibility(policy_order, claims, created)[0].eligible:
                continue
            amount = compute_refund(policy_order, claims, created, prior).amount
        except ClaimError:
            continue
        if amount <= 0:
            continue
        refund = Refund("", order["order_id"], amount, created)
        prior.append(refund)
        out.append((order["order_id"], float(amount), iso(created)))
    out.sort(key=lambda r: (r[2], r[0]))
    return [(f"R{n:04d}", *row) for n, row in enumerate(out, start=1)]


def build_database(path: Path, seed: int = DEFAULT_SEED) -> dict[str, int]:
    rng = random.Random(seed)
    customers = golden.CUSTOMERS + make_customers(rng)
    background = make_background_orders(rng, customers[len(golden.CUSTOMERS):])
    refunds = make_background_refunds(rng, background) + golden.REFUNDS

    orders = [(o[0], o[1], o[2], o[3], float(o[4]), float(o[5])) for o in golden.ORDERS]
    items = [(o[0], *i) for o in golden.ORDERS for i in o[6]]
    for o in background:
        orders.append((o["order_id"], o["customer_id"], o["delivered_at"], o["status"], float(o["coupon"]), float(o["fee"])))
        items.extend((o["order_id"], *i) for i in o["items"])
    orders.sort()
    items.sort(key=lambda r: (r[0], r[1]))
    refunds.sort()

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", sorted(customers))
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
        conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)", items)
        conn.executemany("INSERT INTO refunds VALUES (?, ?, ?, ?)", refunds)
        conn.commit()
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("customers", "orders", "order_items", "refunds")}
    finally:
        conn.close()


def write_cases(out_dir: Path) -> None:
    with open(out_dir / "cases.jsonl", "w", encoding="utf-8", newline="\n") as cases, \
         open(out_dir / "expected.jsonl", "w", encoding="utf-8", newline="\n") as expected:
        for case_line, expected_line in golden.CASES:
            cases.write(json.dumps(case_line, ensure_ascii=False) + "\n")
            expected.write(json.dumps(expected_line, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    counts = build_database(args.out_dir / "saathi_mart.db", args.seed)
    write_cases(args.out_dir)
    print(f"seed={args.seed} " + " ".join(f"{t}={n}" for t, n in counts.items())
          + f" total={sum(counts.values())} cases={len(golden.CASES)}")


if __name__ == "__main__":
    main()
