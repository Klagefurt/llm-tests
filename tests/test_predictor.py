from unittest.mock import patch, MagicMock
import pytest
from src.predictor import rule_based, rule_based_log, zero_shot


# --- Testing zero-shot ---

def test_zero_shot_normalizes_response():
  mock_response = MagicMock()
  mock_response.choices = [MagicMock(message=MagicMock(content="   POSITIVE \n"))]

  with patch("src.predictor.client.chat.completions.create", return_value=mock_response) as mock_create:
    result = zero_shot("Great movie!")

  assert result == "positive"
  mock_create.assert_called_once()


def test_zero_shot_truncates_long_text():
  mock_response = MagicMock()
  mock_response.choices = [MagicMock(message=MagicMock(content="negative"))]
  long_text = "a" * 1500

  with patch("src.predictor.client.chat.completions.create", return_value=mock_response) as mock_create:
    zero_shot(long_text)

  _, kwargs = mock_create.call_args
  assert len(kwargs["messages"][1]["content"]) == 1000


def test_zero_shot_handles_null_content():
  mock_response = MagicMock()
  mock_response.choices = [MagicMock(message=MagicMock(content=""))]

  with patch("src.predictor.client.chat.completions.create", return_value=mock_response) as mock_create:
    result = zero_shot("Such a bad movie =(")
  
  assert result == ""


@pytest.mark.parametrize("text,expected", [
  ("This film is really amazing", "positive"),
  ("I LOVE this movie!", "positive"),
  ("My opinion is simple: this 'product' of film art is awful", "negative"),
  ("Worst movie I have ever seen!", "negative")
])
def test_rule_based(text, expected):
  assert rule_based(text) == expected


@pytest.mark.parametrize("line,expected", [
  ("2026-12-21 GET /api/v1/users status=200", "positive"),
  ("2026-12-21 POST /api/v1/pay status=500", "negative"),
  ("2026-12-21 GET /missing status=404", "negative"),
])
def test_rule_based_log(line, expected):
  assert rule_based_log(line) == expected