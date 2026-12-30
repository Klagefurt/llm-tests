import json
import re
from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel, Field

from src.rank_fusion import scaled_rank_fusion

from src.tool_calls import (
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

class Entity(BaseModel):
    text: str
    type: str

class VerificationRequest(BaseModel):
    text: str
    entities: list[Entity]

class VerificationResult(BaseModel):
    valid: list[Entity] = Field(default_factory=list)
    invalid: list[Entity] = Field(default_factory=list)


def normalize_string(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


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


def identify_tool(
    response: dict[str, Any],
    available_tools: list[str]
) -> ParsedToolCall:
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


def post_hoc_verificate(
    request: VerificationRequest
) -> VerificationResult:
    valid: list[Entity] = []
    invalid: list[Entity] = []

    norm_text = normalize_string(request.text)

    for entity in request.entities:
        norm_entity = normalize_string(entity.text)
        if norm_entity and norm_entity in norm_text:
            valid.append(entity)
        else:
            invalid.append(entity)

    return VerificationResult(valid=valid, invalid=invalid)


def main() -> None:
    path = Path("../data/rankings.json")
    with path.open("r", encoding="utf-8") as f:
        input = json.load(f)

    rankings = input["rankings"]
    k = int(input["k"])

    result = scaled_rank_fusion(rankings=rankings, k=k)

    print(json.dumps([r.model_dump() for r in result]))


if __name__ == "__main__":
    main()
