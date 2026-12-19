# Rounding note: SQLite's ROUND rounds a half away from zero, while pandas rounds
# a half to the even digit, so the two engines can differ by exactly 0.01 on an
# exact half (q08, S1861: SQLite -15.63, pandas -15.62). That is why numbers are
# compared with abs(a - b) <= 0.01 + 1e-9 and not a literal <= 0.01.
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOLERANCE = 0.01 + 1e-9

con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")

queries_text = open("queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", queries_text, flags=re.M)
queries = {}
for name, sql in zip(parts[1::2], parts[2::2]):
    queries[name] = sql.strip().rstrip(";")

# duckdb.sql finds these DataFrames by their variable names, so they keep the table names.
plans = pd.read_sql_query("SELECT * FROM plans", con)
subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
tickets = pd.read_sql_query("SELECT * FROM tickets", con)
monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)


def run_sql(name: str) -> pd.DataFrame:
    return pd.read_sql_query(queries[name], con)


def pandas_q02() -> pd.DataFrame:
    df = subscribers.merge(plans[["plan_id"]], on="plan_id", how="inner")

    df = df.groupby("plan_id").agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", "mean"),
    ).reset_index()
    df["avg_charges_inr"] = df["avg_charges_inr"].round(2)
    df["churn_rate_pct"] = (df["churn_rate_pct"] * 100).round(2)
    df = df.sort_values("plan_id").reset_index(drop=True)

    return df


def pandas_q03() -> pd.DataFrame:
    df = plans.merge(subscribers, on="plan_id", how="left")

    df = df.groupby(["plan_id", "plan_name"])["subscriber_id"].count()
    df = df.reset_index(name="subscribers")
    df = df.sort_values("plan_id").reset_index(drop=True)

    return df


def pandas_q05() -> pd.DataFrame:
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07() -> pd.DataFrame:
    df = subscribers.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]
    ).copy()

    by_city = df.groupby("city")
    df["row_num"] = by_city.cumcount() + 1
    df["rnk"] = by_city["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = by_city["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = by_city["monthly_charges_inr"].transform("mean").round(2)

    df = df[df["row_num"] <= 3]
    df = df[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]
    df = df.sort_values(["city", "row_num"]).reset_index(drop=True)

    return df


def pandas_q08() -> pd.DataFrame:
    df = monthly_usage.sort_values(["subscriber_id", "month"]).copy()

    by_subscriber = df.groupby("subscriber_id")["data_gb"]
    df["prev_gb"] = by_subscriber.shift(1)
    df["avg_3m"] = by_subscriber.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)

    october = df[df["month"] == "2026-10"]
    result = pd.DataFrame({
        "subscriber_id": october["subscriber_id"],
        "usage_oct_gb": october["data_gb"],
        "usage_sep_gb": october["prev_gb"],
        "usage_change_pct": (100 * (october["data_gb"] - october["prev_gb"]) / october["prev_gb"]).round(2),
        "usage_3m_avg_gb": october["avg_3m"].round(2),
    })
    result = result.sort_values("subscriber_id").reset_index(drop=True)

    return result


def duckdb_q07() -> pd.DataFrame:
    return duckdb.sql(queries["q07_top_per_city"]).df()


def duckdb_q08() -> pd.DataFrame:
    return duckdb.sql(queries["q08_usage_trend"]).df()


def frames_match(first: pd.DataFrame, second: pd.DataFrame) -> bool:
    if list(first.columns) != list(second.columns) or len(first) != len(second):
        return False

    first = first.reset_index(drop=True)
    second = second.reset_index(drop=True)

    for column in first.columns:
        a = first[column]
        b = second[column]

        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            close = np.isclose(a.astype(float), b.astype(float), atol=TOLERANCE, rtol=0, equal_nan=True)
            if not close.all():
                return False
        elif not (a.astype(str) == b.astype(str)).all():
            return False

    return True


checks = [
    ("q02_plan_summary", "pandas", pandas_q02),
    ("q03_plan_leftjoin", "pandas", pandas_q03),
    ("q05_set_operations", "pandas", pandas_q05),
    ("q07_top_per_city", "pandas", pandas_q07),
    ("q08_usage_trend", "pandas", pandas_q08),
    ("q07_top_per_city", "duckdb", duckdb_q07),
]

reconciliation = []
for name, engine, other_function in checks:
    sql_df = run_sql(name)
    other_df = other_function()
    reconciliation.append({
        "query": name.split("_")[0],
        "engine": engine,
        "rows_sql": len(sql_df),
        "rows_other": len(other_df),
        "match": frames_match(sql_df, other_df),
    })

reconciliation_df = pd.DataFrame(reconciliation)
reconciliation_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
print(reconciliation_df.to_string(index=False))

unpaged_sql = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"])
unpaged_rows = len(pd.read_sql_query(unpaged_sql, con))
with open("outputs/q01_unpaged_rows.txt", "w") as rows_file:
    rows_file.write(f"{unpaged_rows}\n")
print("q01 unpaged rows:", unpaged_rows)

timed_runs = [
    ("q07", "sqlite", lambda: run_sql("q07_top_per_city")),
    ("q07", "pandas", pandas_q07),
    ("q07", "duckdb", duckdb_q07),
    ("q08", "sqlite", lambda: run_sql("q08_usage_trend")),
    ("q08", "pandas", pandas_q08),
    ("q08", "duckdb", duckdb_q08),
]

timings = []
for query_name, engine, run in timed_runs:
    start = time.perf_counter()
    run()
    seconds = round(time.perf_counter() - start, 4)
    timings.append({"engine": engine, "query": query_name, "seconds": seconds})

timings_df = pd.DataFrame(timings)
timings_df.to_csv("outputs/engine_comparison.csv", index=False)
print(timings_df.to_string(index=False))

shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
con.close()
