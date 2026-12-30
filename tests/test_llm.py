import pytest

from src.llm import Entity, VerificationRequest, VerificationResult, backoff_delays, identify_tool, normalize_string, parse_structured, post_hoc_verificate
from src.tool_calls import InvalidArguments, NoToolCall, ToolCallOk, UnknownTool
from src.rank_fusion import scaled_rank_fusion, Ranking


def test_backoff_delays_standard():
    assert backoff_delays(n_attempts=5, base=1, max_delay=12) == [1, 2, 4, 8, 12]


@pytest.mark.parametrize("base, max_delay", [
    (0, 10),
    (-1, 10),
    (1, 0),
    (1, -5)
])
def test_backoff_delays_invalid_inputs(base, max_delay):
    with pytest.raises(ValueError):
        _ = backoff_delays(n_attempts=3, base=base, max_delay=max_delay)


def test_parse_llm_callable_standard():
    assert parse_structured(
        responses=["not json", "{\"name\":\"X\"}", "{\"name\":\"Y\",\"age\":30}"],
        required_fields=["name", "age"]
    ) == {
      "parsed": {"name": "Y", "age": 30},
      "attempts": 3,
      "errors": ["json_error", "missing_fields"]
    }


def test_parse_llm_callable_no_valid_response():
    assert parse_structured(
        responses=[
            "not json",
            '{"name": "X"}',
            '{"age": 25}',
        ],
        required_fields=["name", "age"]
    ) == {
        "parsed": None,
        "attempts": 3,
        "errors": ["json_error", "missing_fields", "missing_fields"]
    }


def test_parse_llm_callable_no_valid_dict():
    assert parse_structured(
        responses=[
            "[1, 2, 3]",
        ],
        required_fields=["name"]
    ) == {
        "parsed": None,
        "attempts": 1,
        "errors": ["missing_fields"]
    }


def test_identify_tool_ok():
    assert identify_tool(
        response={"choices": [{"message": {"tool_calls": [{"function": {"name": "get_weather", "arguments": "{\"city\": \"СПб\"}"}}]}}]},
        available_tools=["get_weather", "add"]
    ) == ToolCallOk(tool="get_weather", args={"city": "СПб"})


def test_identify_tool_unknown_tool():
    assert identify_tool(
        response={"choices": [{"message": {"tool_calls": [{"function": {"name": "get_weather", "arguments": "{\"city\": \"СПб\"}"}}]}}]},
        available_tools=["get_news", "add", "delete"]
    ) == UnknownTool(tool="get_weather")


def test_identify_tool_no_tool_call_empty():
    assert identify_tool(
        response={"choices": [{"message": {"tool_calls": []}}]},
        available_tools=["get_weather", "add"]
    ) == NoToolCall()


def test_identify_tool_no_tool_call_null():
    assert identify_tool(
        response={"choices": [{"message": {"tool_calls": None}}]},
        available_tools=["get_weather", "add"]
    ) == NoToolCall()


def test_identify_tool_invalid_arguments():
    assert identify_tool(
        response={"choices": [{"message": {"tool_calls": [{"function": {"name": "get_weather", "arguments": "{9.3: \"СПб\"}"}}]}}]},
        available_tools=["get_weather"]
    ) == InvalidArguments()


def test_normalize_string_standard():
    assert normalize_string(
        "Иван\nПетров  работает\nв  Сбербанке"
    ) == "иван петров работает в сбербанке"


def test_post_hoc_verificate_standard():
    request = VerificationRequest(
        text="Иван Петров работает в Сбербанке",
        entities=[
            Entity(text="Иван Петров", type="PERSON"),
            Entity(text="ЦБ РФ", type="ORGANIZATION")
        ]
    )
    expected = VerificationResult(
        valid=[Entity(text="Иван Петров", type="PERSON")],
        invalid=[Entity(text="ЦБ РФ", type="ORGANIZATION")]
    )
    assert post_hoc_verificate(request=request) == expected


def test_scaled_rank_fusion_standard():
    rankings = [["a", "b", "c"]]
    k = 60

    expected = [
        Ranking(doc_id="a", rank=0.016393),
        Ranking(doc_id="b", rank=0.016129),
        Ranking(doc_id="c", rank=0.015873),
    ]
    assert scaled_rank_fusion(rankings=rankings, k=k) == expected