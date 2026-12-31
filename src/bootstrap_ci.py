import numpy as np

from dataclasses  import dataclass


@dataclass(frozen=True)
class BootstrapReport:
  mean: float
  ci_low: float
  ci_high: float
  ci_width: float
  n_samples: int
  confidence_level: float

def compute_bootstrap_ci(
  scores: list[float],
  n_bootstrap: int = 10_000,
  confidence_level: float = 0.95,
  seed: int = 42,
) -> BootstrapReport:
  """Calculates mean and confidence interval for scores array"""
  if not scores:
    raise ValueError("Scores can not be empty")
  if not (0.0 < confidence_level < 1.0):
    raise ValueError("Confidence level must be between 0.0 and 1.0")

  arr = np.asarray(scores, dtype=np.float64)
  n = len(arr)

  rng = np.random.default_rng(seed=seed)
  sample_indices = rng.integers(0, n, size=(n_bootstrap, n))
  bootstrap_means = arr[sample_indices].mean(axis=1)

  alpha = (1.0 - confidence_level) / 2.0
  ci_low = float(np.quantile(bootstrap_means, alpha))
  ci_high = float(np.quantile(bootstrap_means, 1.0 - alpha))
  mean = float(arr.mean())

  return BootstrapReport(
    mean=mean,
    ci_low=ci_low,
    ci_high=ci_high,
    ci_width =ci_high - ci_low,
    n_samples=n,
    confidence_level=confidence_level
  )