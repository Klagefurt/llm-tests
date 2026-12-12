import json
import sys

from pathlib import Path


def backoff_delays(n_attempts: int, base: int, max_delay: int) -> list[int]:
    if base <= 0 or max_delay <= 0:
        raise ValueError("Not allowed")
    if n_attempts <= 0:
        return []
    return [min(base * (2 ** i), max_delay) for i in range(n_attempts)]


def main() -> None:
    path = Path("../data/input.json")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # data = json.load(sys.stdin)

    n_attempts = data["n_attempts"]
    base = data["base"]
    max_delay = data["max_delay"]

    try:
        delays = backoff_delays(n_attempts, base, max_delay)
        print(json.dumps({"delays": delays}))
    except ValueError as e:
        print(json.dumps({"error": str(e)}))


if __name__ == "__main__":
    main()
