import pandas as pd

subscribers_df = pd.read_csv('data/raw_subscribers.csv', dtype=str, keep_default_na=False)
plans_df = pd.read_csv('data/plans.csv', dtype=str, keep_default_na=False)


def is_missing(column: pd.Series) -> pd.Series:
    return column.str.strip().isin(["NA", "null", "None", ""])

missing_tenures_count = is_missing(subscribers_df['tenure_months']).sum()
missing_charges_count = is_missing(subscribers_df["monthly_charges_inr"]).sum()
missing_support_calls_count = is_missing(subscribers_df["support_calls_30d"]).sum()
missing_plan_id_count = is_missing(subscribers_df["plan_id"]).sum()

tenure = pd.to_numeric(subscribers_df["tenure_months"], errors='coerce')
charges = pd.to_numeric(subscribers_df["monthly_charges_inr"], errors='coerce')
total = pd.to_numeric(subscribers_df["total_billed_inr"], errors='coerce')
signup_date = pd.to_datetime(subscribers_df["signup_date"], errors="coerce")
has_plan_id = ~is_missing(subscribers_df["plan_id"])
in_plan = ~subscribers_df["plan_id"].isin(plans_df["plan_id"])

tenure_out_of_range_count = ((tenure < 1) | (tenure > 72)).sum()
monthly_charges_not_positive = (charges <= 0).sum()
billing_total_mismatch = (((tenure >= 1) & (tenure <= 72) & (charges > 0)) & ((tenure * charges) != total)).sum()
total_rows = len(subscribers_df)
exact_duplicate_rows = subscribers_df.duplicated().sum()
key_duplicate_rows_after_exact = (subscribers_df.drop_duplicates().duplicated(subset=["subscriber_id"])).sum()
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
    ("unknown_plan_id", unknown_plan_id)
]

audit_df = pd.DataFrame(audit, columns=["check", "value"])
audit_df.to_csv("outputs/audit_report.csv", index=False)