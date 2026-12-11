import hashlib
import json
import os
import random

import pandas as pd

subscribers_df = pd.read_csv(
    "data/raw_subscribers.csv", dtype=str, keep_default_na=False
)
plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)


def is_missing(column: pd.Series) -> pd.Series:
    return column.str.strip().isin(["NA", "null", "None", ""])


missing_tenures_count = is_missing(subscribers_df["tenure_months"]).sum()
missing_charges_count = is_missing(subscribers_df["monthly_charges_inr"]).sum()
missing_support_calls_count = is_missing(subscribers_df["support_calls_30d"]).sum()
missing_plan_id_count = is_missing(subscribers_df["plan_id"]).sum()

tenure = pd.to_numeric(subscribers_df["tenure_months"], errors="coerce")
charges = pd.to_numeric(subscribers_df["monthly_charges_inr"], errors="coerce")
total = pd.to_numeric(subscribers_df["total_billed_inr"], errors="coerce")
signup_date = pd.to_datetime(subscribers_df["signup_date"], errors="coerce")
has_plan_id = ~is_missing(subscribers_df["plan_id"])
in_plan = ~subscribers_df["plan_id"].isin(plans_df["plan_id"])

tenure_out_of_range_count = ((tenure < 1) | (tenure > 72)).sum()
monthly_charges_not_positive = (charges <= 0).sum()
billing_total_mismatch = (
    ((tenure >= 1) & (tenure <= 72) & (charges > 0)) & ((tenure * charges) != total)
).sum()
total_rows = len(subscribers_df)
exact_duplicate_rows = subscribers_df.duplicated().sum()
key_duplicate_rows_after_exact = (
    subscribers_df.drop_duplicates().duplicated(subset=["subscriber_id"])
).sum()
contract_distinct_raw = subscribers_df["contract"].nunique()
city_distinct_raw = subscribers_df["city"].nunique()
unparseable_signup_date = signup_date.isna().sum()
unknown_plan_id = (has_plan_id & in_plan).sum()

audit = [
    ("rows", total_rows),
    ("exact_duplicate_rows", exact_duplicate_rows),
    ("key_duplicate_rows_after_exact", key_duplicate_rows_after_exact),
    ("missing_tenure_months", missing_tenures_count),
    ("missing_monthly_charges_inr", missing_charges_count),
    ("missing_support_calls_30d", missing_support_calls_count),
    ("missing_plan_id", missing_plan_id_count),
    ("contract_distinct_raw", contract_distinct_raw),
    ("city_distinct_raw", city_distinct_raw),
    ("tenure_out_of_range", tenure_out_of_range_count),
    ("monthly_charges_not_positive", monthly_charges_not_positive),
    ("billing_total_mismatch", billing_total_mismatch),
    ("unparseable_signup_date", unparseable_signup_date),
    ("unknown_plan_id", unknown_plan_id),
]

audit_df = pd.DataFrame(audit, columns=["check", "value"])
audit_df.to_csv("outputs/audit_report.csv", index=False)


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    for column in df.columns:
        df[column] = df[column].str.strip()
        df[column] = df[column].str.replace(r"\s+", " ", regex=True)

        if column != "cancellation_reason":
            df[column] = df[column].replace(["", "NA", "null", "None"], pd.NA)

    return df


def normalize_data(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    df["name"] = df["name"].str.title()
    df["city"] = df["city"].str.title()
    df["contract"] = df["contract"].str.lower()
    df["contract"] = df["contract"].str.replace(" ", "-")
    df["contract"] = df["contract"].str.replace("mnth-to-month", "month-to-month")
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True)
    df["phone"] = df["phone"].str[-10:]

    return df


def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    df = data.drop_duplicates(keep="first")
    df = df.sort_values("last_updated", kind="stable")

    df = df.drop_duplicates(subset=["subscriber_id"], keep="last")

    return df


def reject_bad_plans(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    missing_plans = df["plan_id"].isna()
    unknown_plan = ~missing_plans & ~df["plan_id"].isin(plans_df["plan_id"])

    return df[~missing_plans & ~unknown_plan]


def convert_numbers(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    numeric_columns = ["tenure_months", "monthly_charges_inr", "support_calls_30d"]

    for column in df.columns:
        if column in numeric_columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = (
        pd.NA
    )
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = pd.NA

    return df


def impute_numbers(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(df.groupby("plan_id")["monthly_charges_inr"].transform("median"))

    return df


def clean_signup_date(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")

    return df


def flag_billing_mismatch(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    total = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    checked = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = checked & (total != expected)

    return df


OUTPUT_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]


def finalize(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    for column in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[column] = df[column].astype(int)

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    return df[OUTPUT_COLUMNS]


def run_cleaning(raw: pd.DataFrame):
    """Runs rules 1-10 on a copy of the raw data, writes data/clean/subscribers.csv.
    Returns the clean table, a stats dict, the rejected subscribers and the sha256 of the file."""
    df = clean_data(raw)
    df = normalize_data(df)

    exact_duplicates = int(df.duplicated().sum())
    rows_before_dedup = len(df)
    df = remove_duplicates(df)
    stale_duplicates = rows_before_dedup - exact_duplicates - len(df)

    before_plans = df
    df = reject_bad_plans(df)
    rejected = before_plans[~before_plans.index.isin(df.index)]
    rejected_rows = [
        ("subscriber", row.subscriber_id, "missing_plan_id" if pd.isna(row.plan_id) else "unknown_plan_id")
        for row in rejected.itertuples()
    ]

    df = convert_numbers(df)
    df = impute_numbers(df)
    df = clean_signup_date(df)
    df = flag_billing_mismatch(df)
    df = finalize(df)

    os.makedirs("data/clean", exist_ok=True)
    df.to_csv("data/clean/subscribers.csv", index=False)
    with open("data/clean/subscribers.csv", "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()

    stats = {
        "exact_duplicates_dropped": exact_duplicates,
        "stale_key_duplicates_dropped": stale_duplicates,
        "rejected_subscribers": len(rejected_rows),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df, stats, rejected_rows, digest


def clean_tickets(clean_subscribers: pd.DataFrame):
    from mock_api import MockTicketAPI
    from part_a_ingest import fetch_all

    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(rows).drop_duplicates(subset="ticket_id", keep="first")

    known = tickets["subscriber_id"].isin(clean_subscribers["subscriber_id"])
    rejected = [("ticket", t, "orphan_subscriber") for t in tickets.loc[~known, "ticket_id"]]

    tickets = tickets[known].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="coerce")
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    return tickets, rejected


def clean_usage(clean_subscribers: pd.DataFrame):
    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)

    known = usage["subscriber_id"].isin(clean_subscribers["subscriber_id"])
    rejected = [
        ("monthly_usage", f"{sub}|{month}", "orphan_subscriber")
        for sub, month in zip(usage.loc[~known, "subscriber_id"], usage.loc[~known, "month"])
    ]
    return usage[known].reset_index(drop=True), rejected


def imputation_experiment(clean_subscribers: pd.DataFrame) -> pd.DataFrame:
    df = clean_subscribers[~clean_subscribers["monthly_charges_inr_imputed"]]
    df = df.sort_values("subscriber_id").reset_index(drop=True)

    rng = random.Random(7)
    hidden_positions = rng.sample(range(len(df)), 200)
    hidden = df.iloc[hidden_positions]
    remaining = df.drop(df.index[hidden_positions])

    truth = hidden["monthly_charges_inr"]
    guesses = {
        "global_mean": pd.Series(remaining["monthly_charges_inr"].mean(), index=hidden.index),
        "global_median": pd.Series(remaining["monthly_charges_inr"].median(), index=hidden.index),
        "plan_median": hidden["plan_id"].map(remaining.groupby("plan_id")["monthly_charges_inr"].median()),
    }
    rows = [(name, (truth - guess).abs().mean()) for name, guess in guesses.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    clean_df, stats, rejected_rows, sha_run1 = run_cleaning(subscribers_df)
    _, _, _, sha_run2 = run_cleaning(subscribers_df)

    tickets_df, rejected_tickets = clean_tickets(clean_df)
    tickets_df.to_csv("data/clean/tickets.csv", index=False)

    usage_df, rejected_usage = clean_usage(clean_df)
    usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    rejected_all = rejected_rows + rejected_tickets + rejected_usage
    pd.DataFrame(rejected_all, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    log = dict(stats)
    log.update({
        "tickets_out": len(tickets_df),
        "usage_rows_out": len(usage_df),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": sha_run1,
        "sha256_run2": sha_run2,
    })
    # keep the exact key order from the brief
    order = [
        "exact_duplicates_dropped", "stale_key_duplicates_dropped", "rejected_subscribers",
        "imputed_tenure_months", "imputed_monthly_charges_inr", "imputed_support_calls_30d",
        "billing_mismatch_flagged", "signup_date_invalid_flagged", "subscribers_out",
        "tickets_out", "usage_rows_out", "rejected_tickets", "rejected_usage_rows",
        "sha256_run1", "sha256_run2",
    ]
    with open("outputs/clean_log.json", "w") as f:
        json.dump({k: log[k] for k in order}, f, indent=2)

    imputation_experiment(clean_df).to_csv("outputs/imputation_experiment.csv", index=False)

    print(json.dumps({k: log[k] for k in order}, indent=2))
