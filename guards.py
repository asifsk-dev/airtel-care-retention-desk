import os
import re
from collections import deque

import pandas as pd

MAX_CHARS = 300
BLOCKED_KEYWORDS = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED_CHARS = re.compile(r"(.)\1{7,}")


def guard(text: str) -> str:
    if text is None:
        text = ""
    text = str(text)

    if not text.strip():
        return "empty"

    if len(text) > MAX_CHARS:
        return "too_long"

    lower_text = text.lower()
    for keyword in BLOCKED_KEYWORDS:
        if keyword in lower_text:
            return "blocked_keyword"

    if REPEATED_CHARS.search(text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = deque()

    def allow(self, timestamp: float) -> bool:
        while self.allowed_times and self.allowed_times[0] <= timestamp - self.window_seconds:
            self.allowed_times.popleft()

        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True

        return False


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    guard_tests_df = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    guard_tests_df["got"] = guard_tests_df["text"].map(guard)
    guard_tests_df["pass"] = guard_tests_df["got"] == guard_tests_df["expected"]

    guard_results_df = guard_tests_df[["test_id", "expected", "got", "pass"]]
    guard_results_df.to_csv("outputs/guard_results.csv", index=False)
    print(guard_results_df.to_string(index=False))

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]

    rate_limits = []
    for index, timestamp in enumerate(timestamps):
        rate_limits.append({"index": index, "timestamp": timestamp, "allowed": limiter.allow(timestamp)})

    rate_limits_df = pd.DataFrame(rate_limits)
    rate_limits_df.to_csv("outputs/rate_limit_results.csv", index=False)
    print(rate_limits_df.to_string(index=False))
