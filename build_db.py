import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"

SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
]

SUBSCRIBER_INSERT = """INSERT INTO subscribers
    (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
     monthly_charges_inr, support_calls_30d, autopay, signup_date,
     cancellation_reason, retention_offer_declined, churned)
    VALUES (?, ?, ?, 'Pune', ?, 'month-to-month', 12, 499, 1, 1,
            '2025-01-01', NULL, 0, 0)"""

TICKET_INSERT = """INSERT INTO tickets
    (ticket_id, subscriber_id, created_at, category, channel, priority, city,
     agent_id, resolution_hours, text)
    VALUES ('T9999', ?, '2026-10-01 10:00:00', 'billing', 'call', 'Low',
            'Pune', 'A01', 5.0, 'test ticket')"""

DEFAULTS_INSERT = """INSERT INTO subscribers
    (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
     monthly_charges_inr, autopay, retention_offer_declined, churned)
    VALUES ('S9005', 'Test Five', '9000000005', 'Pune', 'P01',
            'month-to-month', 12, 499, 1, 0, 0)"""

os.makedirs("outputs", exist_ok=True)


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def prepare_subscribers(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    df = df[SUBSCRIBER_COLUMNS]
    df["autopay"] = df["autopay"].map({"Yes": 1, "No": 0})

    for column in ["tenure_months", "support_calls_30d", "autopay", "retention_offer_declined", "churned"]:
        df[column] = df[column].astype(int)

    return df


def count_rows(con: sqlite3.Connection, table_name: str) -> int:
    return con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]


def try_insert(con: sqlite3.Connection, sql: str, params: tuple) -> tuple:
    raised = False
    message = ""

    try:
        con.execute(sql, params)
    except sqlite3.IntegrityError as error:
        raised = True
        message = str(error)

    con.rollback()

    return raised, message


plans_df = pd.read_csv("data/plans.csv")
agents_df = pd.read_csv("data/agents.csv")
subscribers_df = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
tickets_df = pd.read_csv("data/clean/tickets.csv")
usage_df = pd.read_csv("data/clean/monthly_usage.csv")

subscribers_df = prepare_subscribers(subscribers_df)

tables = [
    ("plans", plans_df),
    ("agents", agents_df),
    ("subscribers", subscribers_df),
    ("tickets", tickets_df),
    ("monthly_usage", usage_df),
]

con = connect()
with open("schema.sql", encoding="utf-8") as schema_file:
    con.executescript(schema_file.read())

for table_name, table_df in tables:
    table_df.to_sql(table_name, con, if_exists="append", index=False)
con.commit()

counts = []
for table_name, table_df in tables:
    counts.append({"table": table_name, "rows": count_rows(con, table_name)})

counts_df = pd.DataFrame(counts)
counts_df.to_csv("outputs/db_counts.csv", index=False)
print(counts_df.to_string(index=False))
con.close()

con = connect()
existing_phone = con.execute(
    "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'"
).fetchone()[0]

failing_tests = [
    ("fk_unknown_plan", SUBSCRIBER_INSERT, ("S9001", "Test One", "9000000001", "P99")),
    ("pk_duplicate", SUBSCRIBER_INSERT, ("S0001", "Test Two", "9000000002", "P01")),
    ("unique_phone", SUBSCRIBER_INSERT, ("S9003", "Test Three", existing_phone, "P01")),
    ("not_null_name", SUBSCRIBER_INSERT, ("S9004", None, "9000000004", "P01")),
    ("fk_unknown_subscriber", TICKET_INSERT, ("S9999",)),
]

results = []
for test_name, sql, params in failing_tests:
    raised, message = try_insert(con, sql, params)
    results.append({"test": test_name, "raised": raised, "message": message})

con.execute(DEFAULTS_INSERT)
country, support_calls = con.execute(
    "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9005'"
).fetchone()
con.rollback()

results.append({
    "test": "defaults",
    "raised": False,
    "message": f"country={country};support_calls_30d={support_calls}",
})

results_df = pd.DataFrame(results)
results_df.to_csv("outputs/constraint_tests.csv", index=False)
print(results_df.to_string(index=False))

for row in counts:
    assert count_rows(con, row["table"]) == row["rows"], row["table"]
con.close()
