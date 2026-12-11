import pandas as pd
from collections import Counter

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    try:
        return int(value)
    except ValueError:
        return None


def safe_float(value):
    try:
        return float(value)
    except ValueError:
        return None


def validate_record(record, schema):
    violations = []

    for field, rules in schema.items():
        value = record[field]

        if value.strip() in (["", "NA", "null", "None"]):
            violations.append((field, "required"))
            continue

        if rules["type"] == "int":
            value = safe_int(value)
        elif rules["type"] == "float":
            value = safe_float(value)

        if value is None:
            violations.append((field, "type"))
            continue

        if ("min" in rules) and value < rules["min"]:
            violations.append((field, "min"))

        if ("max" in rules) and value > rules["max"]:
            violations.append((field, "max"))

        if "allowed" in rules and value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def report_stage(stage, path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    counts = Counter()
    bad_rows = 0

    for record in df.to_dict("records"):
        result = validate_record(record, SCHEMA)
        counts.update(result)
        if result:
            bad_rows += 1

    rows = []
    for (field, rule), n in counts.items():
        rows.append((stage, field, rule, n))
    
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


if __name__ == "__main__":
    rows = report_stage("raw", "data/raw_subscribers.csv")
    rows += report_stage("clean", "data/clean/subscribers.csv")
    report = pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"])
    report.to_csv("outputs/validation_report.csv", index=False)
