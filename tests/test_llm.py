import pytest

from llm import backoff_delays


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
