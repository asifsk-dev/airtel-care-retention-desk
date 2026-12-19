import json

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_COLUMNS = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]


def queue_churn_rate(queue: pd.DataFrame) -> tuple:
    subscribers = queue["subscriber_id"].unique()

    churned_count = 0
    for subscriber_id in subscribers:
        churned_count += churned_by_subscriber[subscriber_id]

    return len(subscribers), churned_count / len(subscribers)


results_df = pd.read_csv("outputs/extraction_results.csv")
tickets_df = pd.read_csv("data/clean/tickets.csv")
scores_df = pd.read_csv("outputs/churn_scores.csv")
features_df = pd.read_csv("outputs/subscriber_features.csv")

accepted_df = results_df[results_df["status"] == "accepted"]
accepted_df = accepted_df.merge(tickets_df[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id")
accepted_df = accepted_df.merge(scores_df, on="subscriber_id")
accepted_df["urgency_rank"] = accepted_df["urgency"].map(URGENCY_ORDER)
accepted_df["band_rank"] = accepted_df["risk_band"].map(BAND_ORDER)

urgency_only_df = accepted_df.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
risk_aware_df = accepted_df.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)

risk_aware_df[QUEUE_COLUMNS].to_csv("outputs/priority_queue.csv", index=False)

churned_by_subscriber = dict(zip(features_df["subscriber_id"], features_df["churned"]))
base_churn_rate = features_df["churned"].mean()

urgency_only_subscribers, urgency_only_rate = queue_churn_rate(urgency_only_df)
risk_aware_subscribers, risk_aware_rate = queue_churn_rate(risk_aware_df)

evaluation = {
    "base_churn_rate": round(float(base_churn_rate), 4),
    "urgency_only_distinct_subscribers": urgency_only_subscribers,
    "urgency_only_churn_rate": round(float(urgency_only_rate), 4),
    "risk_aware_distinct_subscribers": risk_aware_subscribers,
    "risk_aware_churn_rate": round(float(risk_aware_rate), 4),
    "risk_aware_lift": round(float(risk_aware_rate / base_churn_rate), 2),
    "urgency_only_low_band_tickets": int((urgency_only_df["risk_band"] == "Low").sum()),
}
with open("outputs/queue_evaluation.json", "w") as evaluation_file:
    json.dump(evaluation, evaluation_file, indent=2)
print(json.dumps(evaluation, indent=2))
print(risk_aware_df[QUEUE_COLUMNS].head(3).to_string(index=False))
