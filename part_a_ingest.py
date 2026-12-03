
import os
import time
import json
import requests
import pandas as pd

from mock_api import MockTicketAPI

api_token = os.environ.get("CARE_API_TOKEN", "demo-key")

max_retries = 5

def check_status(response):
    if response.status_code in (400, 401):
        raise RuntimeError(f"Request failed with status {response.status_code}")

def fetch_all(api, per_page=50, sleep=time.sleep):
    bearer_token = f"Bearer {api_token}"
    page=1
    next_page = True
    consecutive_failures = 0
    
    rows = []
    stats = {
        "api_calls" : 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }
   
    while next_page:
        try:
            stats["api_calls"] += 1
            response = api.get(page=page, per_page=per_page, headers={"Authorization": bearer_token})

        except  requests.exceptions.Timeout:
            consecutive_failures += 1
            stats["timeouts"] += 1

            if consecutive_failures == max_retries:
                raise RuntimeError(f"Function stopped after trying {consecutive_failures} times...")

            wait = 2 ** (consecutive_failures - 1)
            stats["simulated_wait_seconds"] += wait
            print(f"API timeouted, waiting for {wait} seconds before next try ")
            sleep(wait)
            continue
        
        status = response.status_code
        check_status(response) 

        if status == 200:
            data = response.json()
            if len(data) == 0:
                next_page = False
                break            

            stats["pages_with_data"] += 1
            rows.extend(data)
            page += 1
            consecutive_failures = 0

        elif status == 429:
            consecutive_failures += 1
            stats["rate_limited_429"] += 1

            if consecutive_failures == max_retries:
                raise RuntimeError(f"Function stoped after trying {consecutive_failures} times...")

            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                wait = int(retry_after)
            else:
                wait = 2 ** (consecutive_failures - 1)

            stats["simulated_wait_seconds"] += wait
            print(f"API timeouted, waiting for {wait} seconds before next try ")
            sleep(wait)
            continue

        else:
            raise RuntimeError(f"unexpected status {status}")

    return rows, stats

if __name__ == "__main__":
    api = MockTicketAPI()
    
    try:
        rows, stats = fetch_all(api, sleep=lambda s: None)
        report = {}
        report.update(stats)

        raw_rows_fetched = len(rows)

        # remove duplicates
        df = pd.DataFrame(rows)
        df = df.drop_duplicates(subset="ticket_id", keep="first")
        rows = df.to_dict(orient="records")

        unique_tickets = len(rows)
        duplicates_removed = raw_rows_fetched - unique_tickets

        report["raw_rows_fetched"] = raw_rows_fetched
        report["unique_tickets"] = unique_tickets
        report["duplicates_removed"] = duplicates_removed

        fresh_api = MockTicketAPI()
        response = fresh_api.get(page=1, per_page=50)

        try:
            check_status(response)
        except RuntimeError:
            report["auth_failure_status"] = response.status_code
            report["auth_failure_retried"] = fresh_api.calls > 1

        os.makedirs("outputs", exist_ok=True)
        with open("outputs/ingest_report.json", "w") as f:
            json.dump(report, f, indent=2)

    except RuntimeError as err:
        print(f"Error occurred while fetching tickets... {err}")