import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}

os.makedirs("outputs", exist_ok=True)


def extract(ticket_id: str, text: str, max_attempts: int) -> dict:
    feedback = ""
    prompt_chars = 0
    failure_reason = None

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError as error:
            failure_reason = "parse"
            feedback = (
                f"Your previous response was invalid: it was not a single JSON object ({error}). "
                "Reply with the JSON object only, no code fence and no other text."
            )
            continue

        problems = check(result)
        if problems:
            failure_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": None,
            "result": result,
            "prompt_chars": prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": failure_reason,
        "result": None,
        "prompt_chars": prompt_chars,
    }


tickets_df = pd.read_csv("data/clean/tickets.csv")
sample_df = tickets_df.sort_values("ticket_id").head(300).reset_index(drop=True)

raw_texts = sample_df["text"].tolist()
cleaned_texts = []
for text in raw_texts:
    cleaned_texts.append(clean_for_prompt(text))

chars_before = sum(len(text) for text in raw_texts)
chars_after = sum(len(text) for text in cleaned_texts)
prompt_cleaning = {
    "chars_before": chars_before,
    "chars_after": chars_after,
    "reduction_pct": round(100 * (chars_before - chars_after) / chars_before, 2),
}
with open("outputs/prompt_cleaning.json", "w") as cleaning_file:
    json.dump(prompt_cleaning, cleaning_file, indent=2)
print(prompt_cleaning)

tradeoff = []
outcomes_by_attempts = {}
for max_attempts in [1, 2, 3]:
    outcomes = []
    for ticket_id, text in zip(sample_df["ticket_id"], cleaned_texts):
        outcomes.append(extract(ticket_id, text, max_attempts))
    outcomes_by_attempts[max_attempts] = outcomes

    accepted_count = sum(outcome["status"] == "accepted" for outcome in outcomes)
    total_calls = sum(outcome["attempts"] for outcome in outcomes)
    total_prompt_chars = sum(outcome["prompt_chars"] for outcome in outcomes)

    tradeoff.append({
        "max_attempts": max_attempts,
        "accepted": accepted_count,
        "rejected": len(outcomes) - accepted_count,
        "mean_attempts": round(total_calls / len(outcomes), 4),
        "prompt_chars": total_prompt_chars,
    })

tradeoff_df = pd.DataFrame(tradeoff)
tradeoff_df.to_csv("outputs/extraction_tradeoff.csv", index=False)
print(tradeoff_df.to_string(index=False))

results = []
for outcome in outcomes_by_attempts[2]:
    result = outcome["result"] or {}
    results.append({
        "ticket_id": outcome["ticket_id"],
        "status": outcome["status"],
        "attempts": outcome["attempts"],
        "failure_reason": outcome["failure_reason"],
        "issue_type": result.get("issue_type"),
        "urgency": result.get("urgency"),
    })

results_df = pd.DataFrame(results)
results_df.to_csv("outputs/extraction_results.csv", index=False)

accepted_df = results_df[results_df["status"] == "accepted"]
accepted_df = accepted_df.merge(sample_df[["ticket_id", "category"]], on="ticket_id")
agreement = (accepted_df["issue_type"] == accepted_df["category"].map(CATEGORY_TO_ISSUE)).mean()

quality = {"accepted": len(accepted_df), "issue_type_agreement": round(float(agreement), 4)}
with open("outputs/extraction_quality.json", "w") as quality_file:
    json.dump(quality, quality_file, indent=2)
print(quality)
