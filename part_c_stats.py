"""Part C: statistical evidence on resolution times.
Uses the closed tickets (non-empty resolution_hours) of data/clean/tickets.csv
and data/agents.csv.  Usage:  python part_c_stats.py"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
os.makedirs("outputs", exist_ok=True)

tickets = pd.read_csv("data/clean/tickets.csv")
closed = tickets[tickets["resolution_hours"].notna()].copy()
hours = closed["resolution_hours"]
values = hours.to_numpy()  # row order of data/clean/tickets.csv
n = len(hours)
mean = hours.mean()
std_sample = hours.std(ddof=1)
std_population = hours.std(ddof=0)


# ---------- Task 1: describe and flag outliers ----------
q1 = hours.quantile(0.25)
q3 = hours.quantile(0.75)
descriptives = pd.DataFrame({
    "metric": ["n", "mean", "median", "std_sample", "std_population", "skew", "q1", "q3"],
    "value": [n, mean, hours.median(), std_sample, std_population, hours.skew(), q1, q3],
})
descriptives.to_csv("outputs/descriptives.csv", index=False)
print(descriptives.round(3).to_string(index=False))

iqr = q3 - q1
outlier_rows = []
for k in [1.0, 1.5, 3.0]:
    outlier_rows.append({"method": "IQR", "parameter": k,
                         "count": int((hours > q3 + k * iqr).sum())})
z = (hours - mean) / std_population
outlier_rows.append({"method": "z-score", "parameter": 3,
                     "count": int((z.abs() > 3).sum())})
pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)
print(pd.DataFrame(outlier_rows).to_string(index=False))


# ---------- Task 2: sampling and the central limit theorem ----------
def city_tvd(sample):
    """Total variation distance between sample and population city shares."""
    pop_share = closed["city"].value_counts(normalize=True)
    sample_share = sample["city"].value_counts(normalize=True)
    pop_share, sample_share = pop_share.align(sample_share, fill_value=0)
    return 0.5 * (pop_share - sample_share).abs().sum()


samples = {
    "srs": closed.sample(400, random_state=7),
    "stratified": closed.groupby("city", group_keys=False).sample(
        frac=400 / len(closed), random_state=7),
    "convenience": closed.sort_values(["city", "ticket_id"]).head(400),
}
sampling = pd.DataFrame([
    {"method": name, "n": len(s),
     "mean_error": abs(s["resolution_hours"].mean() - mean),
     "city_tvd": city_tvd(s)}
    for name, s in samples.items()
])
sampling.to_csv("outputs/sampling.csv", index=False)
print(sampling.round(3).to_string(index=False))

rng = np.random.default_rng(42)
sample_means = np.array([rng.choice(values, size=50, replace=True).mean()
                         for _ in range(500)])
empirical_sd = sample_means.std(ddof=1)
theoretical_se = std_population / np.sqrt(50)
clt = {
    "empirical_sd_of_means": float(empirical_sd),
    "theoretical_se": float(theoretical_se),
    "ratio": float(empirical_sd / theoretical_se),
    "skew_of_means": float(pd.Series(sample_means).skew()),
    "skew_of_population": float(hours.skew()),
}
with open("outputs/clt.json", "w") as f:
    json.dump(clt, f, indent=2)
print(json.dumps(clt, indent=2))


# ---------- Task 3: five hypothesis tests ----------
def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def two_sided_p(t_stat, dof):
    return 2 * stats.t.sf(abs(t_stat), dof)


tests = []

# T1 one-sample: H0 mean = 24 hours.
t1 = (mean - 24) / (std_sample / np.sqrt(n))
p1 = two_sided_p(t1, n - 1)
tests.append(("T1", "one-sample t: mean resolution hours = 24", t1, n - 1, p1))

# T2 two-sample: weekday against weekend (Welch SE, n1 + n2 - 2 df by design).
created = pd.to_datetime(closed["created_at"])
weekday = hours[created.dt.dayofweek < 5].to_numpy()
weekend = hours[created.dt.dayofweek >= 5].to_numpy()
n_wd, n_we = len(weekday), len(weekend)
se2 = np.sqrt(weekday.var(ddof=1) / n_wd + weekend.var(ddof=1) / n_we)
t2 = (weekday.mean() - weekend.mean()) / se2
df2 = n_wd + n_we - 2
p2 = two_sided_p(t2, df2)
tests.append(("T2", "two-sample t: weekday vs weekend mean resolution hours", t2, df2, p2))

# T3 paired: hours_before - hours_after for the 30 agents.
agents = pd.read_csv("data/agents.csv")
diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
t3 = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
df3 = len(diff) - 1
p3 = two_sided_p(t3, df3)
tests.append(("T3", "paired t: agent hours_before - hours_after = 0", t3, df3, p3))

# T4 one-way ANOVA across the four metro cities.
metro = closed[closed["city"].isin(METROS)]
groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
f4, p4 = stats.f_oneway(*groups)
df4 = len(METROS) - 1  # between groups; within groups is len(metro) - 4
tests.append(("T4", "one-way ANOVA: equal mean resolution hours in 4 metros", f4, df4, p4))

# T5 chi-square test of independence: metro city against channel.
table = pd.crosstab(metro["city"], metro["channel"])
chi2, p5, df5, _ = stats.chi2_contingency(table)
tests.append(("T5", "chi-square: channel mix independent of metro city", chi2, df5, p5))

hypothesis = pd.DataFrame(
    [{"test_id": tid, "description": desc, "statistic": stat, "df": int(dof),
      "p_value": p, "decision": decision(p)} for tid, desc, stat, dof, p in tests])
hypothesis.to_csv("outputs/hypothesis_tests.csv", index=False)
print(hypothesis.to_string(index=False))


# ---------- Task 4: intervals and error rates ----------
ci_rows = []
for city in METROS:
    x = closed.loc[closed["city"] == city, "resolution_hours"]
    m, s, k = x.mean(), x.std(ddof=1), len(x)
    half = stats.t.ppf(0.975, k - 1) * s / np.sqrt(k)
    ci_rows.append({"city": city, "n": k, "mean": m,
                    "ci_low": m - half, "ci_high": m + half})
pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)
print(pd.DataFrame(ci_rows).round(2).to_string(index=False))

error_rows = []
for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    population = values - values.mean() + true_mean
    rng = np.random.default_rng(11)  # fresh generator for each scenario
    crit = stats.t.ppf(0.975, size - 1)
    rejections = 0
    for _ in range(2000):
        x = rng.choice(population, size=size, replace=True)
        t_stat = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(size))
        rejections += abs(t_stat) > crit
    error_rows.append({"true_mean": true_mean, "sample_size": size,
                       "rejection_rate": rejections / 2000})
pd.DataFrame(error_rows).to_csv("outputs/error_rates.csv", index=False)
print(pd.DataFrame(error_rows).to_string(index=False))
