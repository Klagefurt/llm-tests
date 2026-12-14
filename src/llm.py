import json
from pathlib import Path
from typing import Any, TypedDict

from tool_calls import (
    InvalidArguments,
    NoToolCall,
    ParsedToolCall,
    ToolCallOk,
    UnknownTool,
)


class ParseResult(TypedDict):
    parsed: dict[str, Any] | None
    attempts: int
    errors: list[str]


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
) -> ParseResult:
    errors: list[str] = []

    for attempt, response in enumerate(responses, start=1):
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            errors.append("json_error")
            continue

        if not isinstance(parsed, dict):
            errors.append("missing_fields")
            continue

        if not all(field in parsed for field in required_fields):
            errors.append("missing_fields")
            continue

        return ParseResult(
            parsed=parsed,
            attempts=attempt,
            errors=errors
        )

    return ParseResult(
        parsed=None,
        attempts=len(responses),
        errors=errors
    )


def identify_tool(response: dict[str, Any], available_tools: list[str]) -> ParsedToolCall:
    tool_calls = (
        response.get("choices", [{}])[0]
        .get("message", {})
        .get("tool_calls", [])
    )

    if not tool_calls:
        return NoToolCall()

    first_call = tool_calls[0]
    function = first_call.get("function") or {}
    tool_name = function.get("name")

    if tool_name not in available_tools:
        return UnknownTool(tool=tool_name)

    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        return InvalidArguments(tool=tool_name)

    try:
        parsed_args = json.loads(arguments)
    except (json.JSONDecodeError, TypeError, ValueError):
        return InvalidArguments()

    return ToolCallOk(tool=tool_name, args=parsed_args)


def main() -> None:
    path = Path("../data/tool_calls.json")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    response = data["response"]
    available_tools = data["available_tools"]

    parsed: ParsedToolCall = identify_tool(response=response, available_tools=available_tools)
    print(parsed.model_dump_json(exclude_none=True))


if __name__ == "__main__":
    main()
