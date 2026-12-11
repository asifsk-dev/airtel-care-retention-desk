# airtel-care-retention-desk
Masai Capstone project: an offline Python pipeline on synthetic Airtel-style telecom data. Cleans the raw exports, answers questions in SQL, tests the care team's resolution-time promise statistically, trains a churn model and picks the call threshold by cost in INR, and runs a grounded care assistant.

## How to run
```
pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python schema_check.py
```

## README answers for Part A

**A-1.** I found three things that could affect the churn model the most: duplicate rows, incorrect numeric values and inconsistent contract labels. There were 30 exact duplicates and 20 repeated subscriber IDs, which means some customers could be counted twice, even with different churn labels. I also found missing and invalid values in tenure and monthly charges, both of which are important for predicting churn. The contract column had 13 different spellings for just 3 actual values, so I would fix that as well.

**A-2.** I filled the missing monthly charges using the median within each `plan_id`. I used the median because the data has outliers, and the mean would get affected by them. I got an error of 50.25 with the plan median, compared with 187.15 for the overall median and 194.38 for the overall mean. I chose the plan median because charges depend on the plan, although the overall median could be a better option if plan information was unreliable or some plans had very few subscribers.
