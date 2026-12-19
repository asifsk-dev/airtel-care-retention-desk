import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

os.makedirs("outputs", exist_ok=True)

tickets_df = pd.read_csv("data/clean/tickets.csv")
closed_df = tickets_df[tickets_df["resolution_hours"].notna()].copy()
hours = closed_df["resolution_hours"]
hours_values = hours.to_numpy()

n = len(hours)
mean_hours = hours.mean()
std_sample = hours.std(ddof=1)
std_population = hours.std(ddof=0)
q1 = hours.quantile(0.25)
q3 = hours.quantile(0.75)


def city_tvd(sample: pd.DataFrame) -> float:
    population_share = closed_df["city"].value_counts(normalize=True)
    sample_share = sample["city"].value_counts(normalize=True)
    population_share, sample_share = population_share.align(sample_share, fill_value=0)

    return 0.5 * (population_share - sample_share).abs().sum()


def decision(p_value: float) -> str:
    if p_value < ALPHA:
        return "reject_H0"
    return "fail_to_reject_H0"


def two_sided_p(t_stat: float, dof: int) -> float:
    return 2 * stats.t.sf(abs(t_stat), dof)


descriptives = [
    ("n", n),
    ("mean", mean_hours),
    ("median", hours.median()),
    ("std_sample", std_sample),
    ("std_population", std_population),
    ("skew", hours.skew()),
    ("q1", q1),
    ("q3", q3),
]
descriptives_df = pd.DataFrame(descriptives, columns=["metric", "value"])
descriptives_df.to_csv("outputs/descriptives.csv", index=False)
print(descriptives_df.round(3).to_string(index=False))

iqr = q3 - q1
outliers = []
for k in [1.0, 1.5, 3.0]:
    count = int((hours > q3 + k * iqr).sum())
    outliers.append({"method": "IQR", "parameter": k, "count": count})

z_scores = (hours - mean_hours) / std_population
outliers.append({"method": "z-score", "parameter": 3, "count": int((z_scores.abs() > 3).sum())})

outliers_df = pd.DataFrame(outliers)
outliers_df.to_csv("outputs/outliers.csv", index=False)
print(outliers_df.to_string(index=False))

srs_sample = closed_df.sample(400, random_state=7)
stratified_sample = closed_df.groupby("city", group_keys=False).sample(frac=400 / len(closed_df), random_state=7)
convenience_sample = closed_df.sort_values(["city", "ticket_id"]).head(400)

sampling = []
for method, sample in [("srs", srs_sample), ("stratified", stratified_sample), ("convenience", convenience_sample)]:
    sampling.append({
        "method": method,
        "n": len(sample),
        "mean_error": abs(sample["resolution_hours"].mean() - mean_hours),
        "city_tvd": city_tvd(sample),
    })

sampling_df = pd.DataFrame(sampling)
sampling_df.to_csv("outputs/sampling.csv", index=False)
print(sampling_df.round(3).to_string(index=False))

rng = np.random.default_rng(42)
sample_means = []
for i in range(500):
    sample_means.append(rng.choice(hours_values, size=50, replace=True).mean())
sample_means = np.array(sample_means)

empirical_sd = sample_means.std(ddof=1)
theoretical_se = std_population / np.sqrt(50)
clt = {
    "empirical_sd_of_means": float(empirical_sd),
    "theoretical_se": float(theoretical_se),
    "ratio": float(empirical_sd / theoretical_se),
    "skew_of_means": float(pd.Series(sample_means).skew()),
    "skew_of_population": float(hours.skew()),
}
with open("outputs/clt.json", "w") as clt_file:
    json.dump(clt, clt_file, indent=2)
print(json.dumps(clt, indent=2))

tests = []

t1 = (mean_hours - 24) / (std_sample / np.sqrt(n))
p1 = two_sided_p(t1, n - 1)
tests.append(("T1", "one-sample t: mean resolution hours = 24", t1, n - 1, p1))

created_at = pd.to_datetime(closed_df["created_at"])
weekday_hours = hours[created_at.dt.dayofweek < 5].to_numpy()
weekend_hours = hours[created_at.dt.dayofweek >= 5].to_numpy()
n_weekday = len(weekday_hours)
n_weekend = len(weekend_hours)
standard_error = np.sqrt(weekday_hours.var(ddof=1) / n_weekday + weekend_hours.var(ddof=1) / n_weekend)
t2 = (weekday_hours.mean() - weekend_hours.mean()) / standard_error
df2 = n_weekday + n_weekend - 2
p2 = two_sided_p(t2, df2)
tests.append(("T2", "two-sample t: weekday vs weekend mean resolution hours", t2, df2, p2))

agents_df = pd.read_csv("data/agents.csv")
differences = (agents_df["hours_before"] - agents_df["hours_after"]).to_numpy()
t3 = differences.mean() / (differences.std(ddof=1) / np.sqrt(len(differences)))
df3 = len(differences) - 1
p3 = two_sided_p(t3, df3)
tests.append(("T3", "paired t: agent hours_before - hours_after = 0", t3, df3, p3))

metro_df = closed_df[closed_df["city"].isin(METRO_CITIES)]
city_groups = []
for city in METRO_CITIES:
    city_groups.append(metro_df.loc[metro_df["city"] == city, "resolution_hours"])
f4, p4 = stats.f_oneway(*city_groups)
df4 = len(METRO_CITIES) - 1
tests.append(("T4", "one-way ANOVA: equal mean resolution hours in 4 metros", f4, df4, p4))

channel_table = pd.crosstab(metro_df["city"], metro_df["channel"])
chi2, p5, df5, expected = stats.chi2_contingency(channel_table)
tests.append(("T5", "chi-square: channel mix independent of metro city", chi2, df5, p5))

hypothesis = []
for test_id, description, statistic, dof, p_value in tests:
    hypothesis.append({
        "test_id": test_id,
        "description": description,
        "statistic": statistic,
        "df": int(dof),
        "p_value": p_value,
        "decision": decision(p_value),
    })

hypothesis_df = pd.DataFrame(hypothesis)
hypothesis_df.to_csv("outputs/hypothesis_tests.csv", index=False)
print(hypothesis_df.to_string(index=False))

intervals = []
for city in METRO_CITIES:
    city_hours = closed_df.loc[closed_df["city"] == city, "resolution_hours"]
    city_mean = city_hours.mean()
    city_n = len(city_hours)
    half_width = stats.t.ppf(0.975, city_n - 1) * city_hours.std(ddof=1) / np.sqrt(city_n)
    intervals.append({
        "city": city,
        "n": city_n,
        "mean": city_mean,
        "ci_low": city_mean - half_width,
        "ci_high": city_mean + half_width,
    })

intervals_df = pd.DataFrame(intervals)
intervals_df.to_csv("outputs/confidence_intervals.csv", index=False)
print(intervals_df.round(2).to_string(index=False))

error_rates = []
for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    population = hours_values - hours_values.mean() + true_mean
    rng = np.random.default_rng(11)
    critical_value = stats.t.ppf(0.975, sample_size - 1)

    rejections = 0
    for i in range(2000):
        sample = rng.choice(population, size=sample_size, replace=True)
        t_stat = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(sample_size))
        if abs(t_stat) > critical_value:
            rejections += 1

    error_rates.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejections / 2000,
    })

error_rates_df = pd.DataFrame(error_rates)
error_rates_df.to_csv("outputs/error_rates.csv", index=False)
print(error_rates_df.to_string(index=False))
