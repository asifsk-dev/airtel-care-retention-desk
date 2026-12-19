import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "description": "one sentence explaining the extraction"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False, "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text: str) -> str:
    return " ".join(text.replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    lines = []
    lines.append("Write only valid JSON following this contract.")
    lines.append(json.dumps(CONTRACT, indent=2))

    if feedback:
        lines.append(feedback)

    lines.append("MESSAGE: " + text)

    return "\n".join(lines)


def parse(raw: str) -> dict:
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"not valid JSON ({error})") from error

    if not isinstance(result, dict):
        raise ValueError("the JSON is not an object")

    return result


def type_is_ok(value, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise KeyError(expected_type)


def check(result: dict) -> list:
    problems = []

    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue

        value = result[key]

        if value is None:
            if not rule["nullable"]:
                problems.append(f"{key} must not be null")
            continue

        if not type_is_ok(value, rule["type"]):
            problems.append(f"{key} must be a {rule['type']}, got {value!r}")
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"{key} must be one of {rule['allowed']}, got {value!r}")

    return problems
