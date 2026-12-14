# airtel-care-retention-desk
Masai Capstone project: an offline Python pipeline on synthetic Airtel-style telecom data. Cleans the raw exports, answers questions in SQL, tests the care team's resolution-time promise statistically, trains a churn model and picks the call threshold by cost in INR, and runs a grounded care assistant.

## How to run
```
pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python schema_check.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
pytest -q tests/test_charts.py
```

## README answers for Part A

**A-1.** I found three things that could affect the churn model the most: duplicate rows, incorrect numeric values and inconsistent contract labels. There were 30 exact duplicates and 20 repeated subscriber IDs, which means some customers could be counted twice, even with different churn labels. I also found missing and invalid values in tenure and monthly charges, both of which are important for predicting churn. The contract column had 13 different spellings for just 3 actual values, so I would fix that as well.

**A-2.** I filled the missing monthly charges using the median within each `plan_id`. I used the median because the data has outliers, and the mean would get affected by them. I got an error of 50.25 with the plan median, compared with 187.15 for the overall median and 194.38 for the overall mean. I chose the plan median because charges depend on the plan, although the overall median could be a better option if plan information was unreliable or some plans had very few subscribers.

## README answers for Part B

**B-1.** For a nightly job on 100 million rows I would use DuckDB for both q07 and q08. In my run on this small table, q08 took 0.0125 s in DuckDB, 0.0406 s in SQLite and 0.0677 s in pandas. For q07 all three engines took about 0.01 s (DuckDB 0.0088 s, pandas 0.0085 s, SQLite 0.0105 s). These timings come from 2,388 subscribers, so they don't prove much by themselves. The real reasons are that DuckDB is a columnar engine that runs window functions in parallel and can work on data bigger than memory. pandas would have to load all 100 million rows into RAM, and SQLite is built for row-by-row transactions, not large scans. In q05, UNION ALL gives 1,501 and UNION gives 1,261. The 240 subscribers who raised both a billing and a router ticket are counted twice in UNION ALL. UNION is right when the question is "how many different subscribers", because each person is counted once. UNION ALL is right when you want every occurrence, for example the total workload across the two queues, or when you already know the two sides don't overlap and want to skip the cost of removing duplicates.

**B-2.**
- `fk_unknown_plan`: stops a subscriber from being saved with a plan that doesn't exist (a typo like P99). Without it, the INNER JOIN in q02 would silently drop that subscriber, and their charges and churn would be missing from the plan summary and from the feature table.
- `pk_duplicate`: stops the same subscriber_id from being loaded twice (for example, a re-run import). Without it, that customer would be counted twice in every count, average and churn rate, and joins on subscriber_id would duplicate their tickets.
- `unique_phone`: stops two subscriber records from sharing one phone number (a copy-paste or merge mistake). Without it, a retention call or SMS could reach the wrong customer, and two records could really be one person counted twice.
- `not_null_name`: stops a subscriber from being saved without a name (a broken or partial row). Without it, care agents would see blank customers, and reports or messages that use the name would show empty values.
- `fk_unknown_subscriber`: stops a ticket from being saved for a subscriber who doesn't exist (S9999). Without it, the ticket would be an orphan: it would count in ticket totals but never join to a subscriber, so tickets_90d in the feature table would not add up to the real ticket count.

## README answers for Part C

**C-1.**
- **T1 (one-sample t-test).** H0: the mean resolution time of closed tickets is 24 hours. H1: it is not 24 hours. I used a one-sample t-test because there is one group compared with a fixed target, and the population standard deviation is unknown. t = 7.30, df 3491, p < 0.001, so I reject H0. In plain words: tickets take about 26.1 hours on average, which is clearly longer than the 24-hour promise.
- **T2 (two-sample t-test).** H0: weekday and weekend tickets have the same mean resolution time. H1: the means differ. I used an independent two-sample test because each ticket is either a weekday ticket or a weekend ticket, so the two groups are separate and not paired. t = −1.34, df 3490, p = 0.18, so I fail to reject H0. In plain words: weekend tickets (26.7 h) are not resolved meaningfully slower than weekday tickets (25.8 h); the gap could be chance.
- **T3 (paired t-test).** H0: the mean of hours_before − hours_after across the 30 agents is 0. H1: it is not 0. I used a paired test because the same agent is measured twice, so each agent's two numbers belong together. t = 4.82, df 29, p < 0.001, so I reject H0. In plain words: agents now resolve tickets about 2.5 hours faster than before.
- **T4 (one-way ANOVA).** H0: the four metro cities have the same mean resolution time. H1: at least one city's mean is different. I used ANOVA because there are four groups, not two; running six separate t-tests would raise the chance of a false alarm. F = 12.38, df 3 (between groups), p < 1e−6, so I reject H0. In plain words: resolution time really differs by city, with Hyderabad slowest (30.1 h) and Bengaluru fastest (23.5 h).
- **T5 (chi-square test of independence).** H0: the channel mix (app, call, store) does not depend on the metro city. H1: it does. I used chi-square because both variables are categories and the data is a count table, not a mean. χ² = 42.39, df 6, p < 1e−5, so I reject H0. In plain words: customers in different cities contact us through different channels; for example, Hyderabad uses calls for half its tickets, against about a third elsewhere.

**C-2.** The Type I error rate is the rejection rate when the true mean really is 24: I measured 0.0685 with 40 tickets per study and 0.0555 with 160. Both are close to the 5% we set, and closer at 160 because the skewed data affects the t-test less in bigger samples. When the true mean is 28 hours, the power is 0.26 with 40 tickets (a real 4-hour slip is missed 74% of the time) and 0.8915 with 160 tickets (missed only about 11% of the time). Moving from 40 to 160 tickets costs 120 extra tickets to review per study, four times the work, but it raises the chance of catching a real slip from about 1 in 4 to about 9 in 10. I think that cost is worth it for a public promise.

**C-3.**
- **City bar chart.** Audience: care operations managers who allocate staff by city. Message: Hyderabad is slowest at 30.1 hours, while Bengaluru is fastest at 23.5 hours. A bar chart fits because it compares one number across a few categories, and starting the y-axis at 0 keeps the bar lengths honest.
- **Resolution time histogram.** Audience: the analytics team and whoever owns the 24-hour promise. Message: resolution time is right-skewed, with a median of 21.9 hours but a mean of 26.1 hours pulled up by a long tail of slow tickets. A histogram fits because the message is about the shape of one numeric variable, which a single average would hide.
- **Correlation heatmap.** Audience: the data scientists building the churn model in Part D. Message: churn moves most with retention_offer_declined (r = 0.82), which is suspiciously high and may be a leak, since an offer is usually made only once a customer is already leaving. A heatmap fits because it shows every pair of numeric features at once, so strong or suspicious relationships stand out by colour.

**C-4.** I would use the IQR rule with k = 1.5. It sends 160 tickets (those above 59.9 hours) for manual review, about 4.6% of closed tickets. That is a workload one reviewer can handle, and it is the standard fence that does not depend on the mean and standard deviation, which the long tail itself inflates. A looser rule (k = 1.0, above 50.9 hours) would send 254 tickets, about 60% more review work, and many of them are only slow, not broken. A stricter rule (k = 3.0, above 86.9 hours) sends only 34 tickets and would miss the 126 tickets between 60 and 87 hours that still badly break the 24-hour promise. The z-score rule at 3 (above 76.2 hours, 64 tickets) sits in between, but it assumes a roughly normal shape, which this skew of 2.06 does not have.
