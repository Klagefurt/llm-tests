import pytest

from llm import backoff_delays, parse_structured, ParseResult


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
        backoff_delays(n_attempts=3, base=base, max_delay=max_delay)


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
