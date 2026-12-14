# Rounding note: SQLite's ROUND rounds a half away from zero, while pandas rounds
# a half to the even digit, so the two engines can differ by exactly 0.01 on an
# exact half (q08, S1861: SQLite -15.63, pandas -15.62). That is why numbers are
# compared with abs(a - b) <= 0.01 + 1e-9 and not a literal <= 0.01.
"""Part B, Task 4: recompute q02, q03, q05, q07, q08 in pandas and q07 in DuckDB,
compare with SQLite, count the unpaged q01 rows, time q07/q08 in three engines,
and copy the q09 output to outputs/subscriber_features.csv.
Run after build_db.py and run_queries.py.  Usage:  python part_b_reconcile.py"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9

con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")

# The named queries, parsed the same way run_queries.py does.
text = open("queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
queries = {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def run_sql(name):
    return pd.read_sql_query(queries[name], con)


# The tables as DataFrames (the same rows the database holds).
plans = pd.read_sql_query("SELECT * FROM plans", con)
subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
tickets = pd.read_sql_query("SELECT * FROM tickets", con)
monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)


# ---------- pandas versions ----------
def pandas_q02():
    df = subscribers.merge(plans[["plan_id"]], on="plan_id", how="inner")
    out = df.groupby("plan_id").agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", "mean"),
    ).reset_index()
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (out["churn_rate_pct"] * 100).round(2)
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q03():
    df = plans.merge(subscribers, on="plan_id", how="left")
    out = (df.groupby(["plan_id", "plan_name"])["subscriber_id"].count()
           .reset_index(name="subscribers"))
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q05():
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07():
    df = subscribers.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]).copy()
    by_city = df.groupby("city")
    df["row_num"] = by_city.cumcount() + 1
    df["rnk"] = by_city["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = by_city["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = by_city["monthly_charges_inr"].transform("mean").round(2)
    df = df[df["row_num"] <= 3]
    cols = ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
            "dense_rnk", "city_avg_charges_inr"]
    return df[cols].sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08():
    df = monthly_usage.sort_values(["subscriber_id", "month"]).copy()
    by_sub = df.groupby("subscriber_id")["data_gb"]
    df["prev_gb"] = by_sub.shift(1)
    df["avg_3m"] = by_sub.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    oct_ = df[df["month"] == "2026-10"]
    out = pd.DataFrame({
        "subscriber_id": oct_["subscriber_id"],
        "usage_oct_gb": oct_["data_gb"],
        "usage_sep_gb": oct_["prev_gb"],
        "usage_change_pct": (100 * (oct_["data_gb"] - oct_["prev_gb"]) / oct_["prev_gb"]).round(2),
        "usage_3m_avg_gb": oct_["avg_3m"].round(2),
    })
    return out.sort_values("subscriber_id").reset_index(drop=True)


# ---------- DuckDB versions (the same SQL, run on the DataFrames above) ----------
def duckdb_q07():
    return duckdb.sql(queries["q07_top_per_city"]).df()


def duckdb_q08():
    return duckdb.sql(queries["q08_usage_trend"]).df()


# ---------- comparison ----------
def frames_match(a, b):
    """Same columns, same rows in the same order; numbers within 0.01."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            ok = np.isclose(x.astype(float), y.astype(float),
                            atol=TOL, rtol=0, equal_nan=True)
            if not ok.all():
                return False
        elif not (x.astype(str) == y.astype(str)).all():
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
rows = []
for name, engine, fn in checks:
    sql_df = run_sql(name)
    other = fn()
    rows.append({"query": name.split("_")[0], "engine": engine,
                 "rows_sql": len(sql_df), "rows_other": len(other),
                 "match": frames_match(sql_df, other)})
recon = pd.DataFrame(rows)
recon.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
print(recon.to_string(index=False))

# ---------- q01 without LIMIT/OFFSET ----------
unpaged_sql = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"])
n_unpaged = len(pd.read_sql_query(unpaged_sql, con))
with open("outputs/q01_unpaged_rows.txt", "w") as f:
    f.write(f"{n_unpaged}\n")
print("q01 unpaged rows:", n_unpaged)

# ---------- engine timings (informational) ----------
timings = []
for name, runners in [
    ("q07_top_per_city", {"sqlite": lambda: run_sql("q07_top_per_city"),
                          "pandas": pandas_q07, "duckdb": duckdb_q07}),
    ("q08_usage_trend", {"sqlite": lambda: run_sql("q08_usage_trend"),
                         "pandas": pandas_q08, "duckdb": duckdb_q08}),
]:
    for engine, fn in runners.items():
        start = time.perf_counter()
        fn()
        timings.append({"engine": engine, "query": name.split("_")[0],
                        "seconds": round(time.perf_counter() - start, 4)})
timing_df = pd.DataFrame(timings)
timing_df.to_csv("outputs/engine_comparison.csv", index=False)
print(timing_df.to_string(index=False))

# ---------- the feature table for Part D ----------
shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
con.close()
