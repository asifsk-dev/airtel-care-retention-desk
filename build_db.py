"""Part B, Tasks 1-2: build data/care.db from schema.sql and the clean files,
write outputs/db_counts.csv, then prove the constraints work and write
outputs/constraint_tests.csv.  Usage:  python build_db.py"""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"
os.makedirs("outputs", exist_ok=True)


def connect():
    # Foreign keys are only enforced when every connection turns them on.
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


# ---------- Task 1: schema and load ----------
plans = pd.read_csv("data/plans.csv")
agents = pd.read_csv("data/agents.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
tickets = pd.read_csv("data/clean/tickets.csv")
usage = pd.read_csv("data/clean/monthly_usage.csv")

# Bookkeeping columns from Part A stay out of the database.
subscriber_cols = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
]
subscribers = subscribers[subscriber_cols].copy()
subscribers["autopay"] = subscribers["autopay"].map({"Yes": 1, "No": 0})
for col in ["tenure_months", "support_calls_30d", "autopay",
            "retention_offer_declined", "churned"]:
    subscribers[col] = subscribers[col].astype(int)

con = connect()
with open("schema.sql", encoding="utf-8") as f:
    con.executescript(f.read())

# Parents before children, so every foreign key finds its row.
tables = [
    ("plans", plans),
    ("agents", agents),
    ("subscribers", subscribers),
    ("tickets", tickets),
    ("monthly_usage", usage),
]
for name, df in tables:
    df.to_sql(name, con, if_exists="append", index=False)
con.commit()

counts = []
for name, _ in tables:
    n = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
    counts.append({"table": name, "rows": n})
pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)
print(pd.DataFrame(counts).to_string(index=False))
con.close()


# ---------- Task 2: prove the constraints work ----------
con = connect()
existing_phone = con.execute(
    "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]

SUB_INSERT = """INSERT INTO subscribers
    (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
     monthly_charges_inr, support_calls_30d, autopay, signup_date,
     cancellation_reason, retention_offer_declined, churned)
    VALUES (?, ?, ?, 'Pune', ?, 'month-to-month', 12, 499, 1, 1,
            '2025-01-01', NULL, 0, 0)"""

failing_tests = [
    ("fk_unknown_plan", SUB_INSERT, ("S9001", "Test One", "9000000001", "P99")),
    ("pk_duplicate", SUB_INSERT, ("S0001", "Test Two", "9000000002", "P01")),
    ("unique_phone", SUB_INSERT, ("S9003", "Test Three", existing_phone, "P01")),
    ("not_null_name", SUB_INSERT, ("S9004", None, "9000000004", "P01")),
    ("fk_unknown_subscriber",
     """INSERT INTO tickets (ticket_id, subscriber_id, created_at, category,
            channel, priority, city, agent_id, resolution_hours, text)
        VALUES ('T9999', ?, '2026-10-01 10:00:00', 'billing', 'call', 'Low',
                'Pune', 'A01', 5.0, 'test ticket')""",
     ("S9999",)),
]

results = []
for test, sql, params in failing_tests:
    raised, message = False, ""
    try:
        con.execute(sql, params)
    except sqlite3.IntegrityError as e:
        raised, message = True, str(e)
    con.rollback()  # never keep a test row
    results.append({"test": test, "raised": raised, "message": message})

# Defaults: leave out country and support_calls_30d, read them back.
con.execute("""INSERT INTO subscribers
    (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
     monthly_charges_inr, autopay, retention_offer_declined, churned)
    VALUES ('S9005', 'Test Five', '9000000005', 'Pune', 'P01',
            'month-to-month', 12, 499, 1, 0, 0)""")
country, calls = con.execute(
    "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9005'"
).fetchone()
con.rollback()
results.append({"test": "defaults", "raised": False,
                "message": f"country={country};support_calls_30d={calls}"})

pd.DataFrame(results).to_csv("outputs/constraint_tests.csv", index=False)
print(pd.DataFrame(results).to_string(index=False))

# The rollbacks must leave the counts unchanged.
for row in counts:
    n = con.execute(f"SELECT COUNT(*) FROM {row['table']}").fetchone()[0]
    assert n == row["rows"], (row["table"], n)
con.close()
