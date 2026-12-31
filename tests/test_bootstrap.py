import pytest
from src.bootstrap_ci import compute_bootstrap_ci


class TestComputeBootstrapCI:
  def test_constant_scores_give_zero_width(self) -> None:
    scores = [1.0] * 40
    # Confidence level = 0.95
    report = compute_bootstrap_ci(scores=scores, n_bootstrap=1000, seed=42)

    assert report.mean == 1.0
    assert report.ci_high == 1.0
    assert report.ci_low == 1.0
    assert report.ci_width == 0.0
    assert report.n_samples == 40

  def test_binary_scores_bounds_and_reproducibility(self) -> None:
    # Имитируем 40 вопросов: 30 попаданий (1.0) и 10 промахов (0.0) -> Recall@5 = 0.75
    scores = [1.0] * 30 + [0.0] * 10
    r1 = compute_bootstrap_ci(scores, n_bootstrap=5000, seed=123)
    r2 = compute_bootstrap_ci(scores, n_bootstrap=5000, seed=123)

    assert r1 == r2  # детерминированность при одном seed
    assert r1.mean == pytest.approx(0.75)
    assert 0.0 <= r1.ci_low < r1.mean < r1.ci_high <= 1.0
    assert r1.ci_width == pytest.approx(r1.ci_high - r1.ci_low)

  def test_wider_interval_for_higher_confidence(self) -> None:
    scores = [1.0] * 25 + [0.0] * 25
    ci_90 = compute_bootstrap_ci(scores, confidence_level=0.90, seed=42)
    ci_99 = compute_bootstrap_ci(scores, confidence_level=0.99, seed=42)

    assert ci_99.ci_width > ci_90.ci_width

  def test_invalid_inputs_raise(self) -> None:
    with pytest.raises(ValueError):
        compute_bootstrap_ci([])
    with pytest.raises(ValueError):
        compute_bootstrap_ci([1.0, 0.0], confidence_level=1.5)

