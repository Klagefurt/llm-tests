import json
import sys
from pathlib import Path
from typing import Any


def backoff_delays(
    n_attempts: int,
    base: int,
    max_delay: int
) -> list[int]:
    if base <= 0 or max_delay <= 0:
        raise ValueError("Not allowed")
    if n_attempts <= 0:
        return []
    return [min(base * (2 ** i), max_delay) for i in range(n_attempts)]


def parse_structured(
    responses: list[str],
    required_fields: list[str]
) -> dict[str, Any]:
    errors: list[str] = []

    for attempt, response in enumerate(responses, start=1):
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            errors.append("json_error")
            continue

        if not isinstance(parsed, dict):
            errors.append("missing_field")
            continue

        if not all(field in parsed for field in required_fields):
            errors.append("missing_fields")
            continue

        return {
            "parsed": parsed,
            "attempts": attempt,
            "errors": errors
        }

    return {
        "parsed": None,
        "attempts": len(responses),
        "errors": errors
    }


def main() -> None:
    pass
    # path = Path("../data/input.json")
    # with path.open("r", encoding="utf-8") as f:
    #     data = json.load(f)

    #     data = json.load(sys.stdin)
    #     json.dump(sys.stdout)



if __name__ == "__main__":
    main()
