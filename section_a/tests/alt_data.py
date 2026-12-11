"""An evaluator-style alternate database and document folders, built on the fly.

Nothing here shares an ID, SKU, price or article with the bundled dataset. The
tables have the assignment's column names but no declared types, so values keep
the storage class inserted (TEXT flags, REAL quantities, naive timestamps).

Hand-calculated facts used by the integration tests (as_of = AS_OF):

ZX-9001 (U-42 Leela Varma, gold until the end of 2026-04-01)
  delivered 2026-03-05 18:30 (no offset -> IST): 17.5 h before as_of
  veg-77 perishable 3 x 33.33 = 99.99, dry-12 1 x 450.01 = 450.01; items 550.00
  coupon 55: shares 10.00 / 45.00 (99.99*55/550 = 9.999, leftover paisa to veg-77)
  delivery fee 19.50; paid 550.00 - 55 + 19.50 = 514.50; RF-1 of 20.00 already refunded
  claim 2 x veg-77: (99.99 - 10.00) x 2/3 = 59.9933 -> 59.99
  whole order: items 89.99 + 405.01 = 495.00, no fee (earlier refund), capped at 514.50 - 20 = 494.50
ZX-9100 (U-90): gift-box 1 x 5200.00 delivered 50 h before as_of -> claim value 5200.00 > 5000
ZX-9200 (U-77): three refunds RF-21..23 inside the 30 days before as_of, RF-20 one minute outside
"""

import sqlite3
from pathlib import Path

AS_OF = "2026-03-06T12:00:00+05:30"

UNTYPED_SCHEMA = """
CREATE TABLE customers (customer_id, name, tier, tier_valid_until);
CREATE TABLE orders (order_id, customer_id, delivered_at, status, coupon_inr, delivery_fee_inr);
CREATE TABLE order_items (order_id, sku, name, perishable, qty, unit_price_inr);
CREATE TABLE refunds (refund_id, order_id, amount_inr, created_at);
"""

CUSTOMERS = [
    ("U-42", "Leela Varma", "gold", "2026-04-01"),
    ("U-77", "Sunil Rao", "standard", None),
    ("U-78", "Sunil Rao", "silver", "2027-01-01"),
    ("U-90", "Meghna Kapoor", "standard", None),
]
ORDERS = [
    ("ZX-9001", "U-42", "2026-03-05 18:30:00", "delivered", 55, 19.5),
    ("ZX-9002", "U-42", None, "cancelled", 0, 0),
    ("ZX-9100", "U-90", "2026-03-04T10:00:00+05:30", "delivered", 0, 40),
    ("ZX-9199", "U-77", "2026-02-03T10:00:00+05:30", "delivered", 0, 0),
    ("ZX-9200", "U-77", "2026-03-05T09:00:00+05:30", "delivered", 0, 0),
    ("ZX-9201", "U-77", "2026-02-09T10:00:00+05:30", "delivered", 0, 0),
    ("ZX-9202", "U-77", "2026-02-19T10:00:00+05:30", "delivered", 0, 0),
    ("ZX-9203", "U-77", "2026-02-28T10:00:00+05:30", "delivered", 0, 0),
    ("ZX-9300", "U-78", "2026-03-01T10:00:00+05:30", "delivered", 0, 25),
    ("ZX-9400", "U-90", None, "delivered", 0, 0),       # inconsistent: delivered without a time
    ("ZX-9401", "U-90", "2026-03-05T10:00:00+05:30", "delivered", 1000, 0),  # coupon above the item total
]
ITEMS = [
    ("ZX-9001", "veg-77", "Methi Bunch Large", "1", 3.0, 33.33),
    ("ZX-9001", "dry-12", "Kaju 500g", "0", 1, "450.01"),
    ("ZX-9002", "dry-12", "Kaju 500g", 0, 1, 450.01),
    ("ZX-9100", "gift-box", "Festival Gift Box", 0, 1, 5200),
    ("ZX-9100", "tea-tin", "Tea Tin 250g", 0, 2, 300),
    ("ZX-9199", "soap-1", "Soap Bar", 0, 1, 60),
    ("ZX-9200", "rice-10", "Rice 10kg", 0, 1, 800),
    ("ZX-9201", "oil-2", "Groundnut Oil 2L", 0, 1, 300),
    ("ZX-9202", "dal-1", "Moong Dal 1kg", 0, 1, 150),
    ("ZX-9203", "salt-1", "Rock Salt 1kg", 0, 1, 20),
    ("ZX-9300", "ghee-1", "Ghee 500ml", 0, 1, 350),
    ("ZX-9400", "misc-1", "Misc Item", 0, 1, 100),
    ("ZX-9401", "misc-2", "Misc Item Two", 0, 1, 100),
]
REFUNDS = [
    ("RF-1", "ZX-9001", 20, "2026-03-06T09:00:00+05:30"),
    ("RF-20", "ZX-9199", 60, "2026-02-04T11:59:00+05:30"),
    ("RF-21", "ZX-9201", 300, "2026-02-10T10:00:00+05:30"),
    ("RF-22", "ZX-9202", 150, "2026-02-20T10:00:00+05:30"),
    ("RF-23", "ZX-9203", 20, "2026-03-01T10:00:00+05:30"),
]

DOCS_A = {
    "KB-901.md": "# Fresh produce credits\n\nMethi, spinach and other greens are fresh produce. Credits for spoiled greens "
                 "must be requested within 48 hours of delivery.\n",
    "KB-902.md": "# Quasar voucher scheme\n\nThe quasar voucher gives members extra savings on dry fruit tins.\n",
    "KB-A07.md": "Methi kharab ho gayi\n\nAgar methi ya palak kharab nikle to 48 ghante me batayein.\n",
}
DOCS_B = {
    "KB-777.md": "# Nebula returns\n\nNebula returns are handled by the nebula desk within 7 days.\n",
    "KB-778.md": "# Parcel lockers\n\nLocker deliveries are collected from the locker wall.\n",
}


def build_alternate_db(path: Path) -> Path:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(UNTYPED_SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", CUSTOMERS)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", ORDERS)
        conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)", ITEMS)
        conn.executemany("INSERT INTO refunds VALUES (?, ?, ?, ?)", REFUNDS)
        conn.commit()
    finally:
        conn.close()
    return path


def build_docs(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / name).write_text(text, encoding="utf-8")
    return directory
