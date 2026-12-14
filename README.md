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
