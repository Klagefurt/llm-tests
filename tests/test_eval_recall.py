import pytest

from src.eval_recall import recall_at_k


class TestRecallAtk:
  def test_exact_hit_in_top_k(self):
    retrieved = ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    relevant = ["doc-3"]
    assert recall_at_k(retrieved, relevant, 5) == 1.0

  def test_hit_outside_top_k(self):
    retrieved = ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    relevant = ["doc-6"]
    assert recall_at_k(retrieved, relevant, 5) == 0.0

  def test_partial_hit_in_top_k(self):
    retrieved = ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    relevant = ["doc-62", "doc-2"]
    assert recall_at_k(retrieved, relevant, 5) == 0.5

  @pytest.mark.parametrize("retrieved, relevant, k", [
    ([], ["doc-1"], 5),
    (["doc-2"], [], 5),
    ([], [], 5),
    (["doc-1"], ["doc-1"], 0)
  ])
  def test_empty_inputs(self, retrieved, relevant, k):
    assert recall_at_k(retrieved, relevant, k) == 0.0