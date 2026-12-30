import pytest
from unittest.mock import MagicMock

from src.eval_recall import recall_at_k, collect_per_query_recalls


class TestRecallAtk:
  def test_exact_hit_in_top_k(self) -> None:
    retrieved = ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    relevant = ["doc-3"]
    assert recall_at_k(retrieved, relevant, 5) == 1.0

  def test_hit_outside_top_k(self) -> None:
    retrieved = ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    relevant = ["doc-6"]
    assert recall_at_k(retrieved, relevant, 5) == 0.0

  def test_partial_hit_in_top_k(self) -> None:
    retrieved = ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    relevant = ["doc-62", "doc-2"]
    assert recall_at_k(retrieved, relevant, 5) == 0.5

  @pytest.mark.parametrize("retrieved, relevant, k", [
    ([], ["doc-1"], 5),
    (["doc-2"], [], 5),
    ([], [], 5),
    (["doc-1"], ["doc-1"], 0)
  ])
  def test_empty_inputs(self, retrieved, relevant, k) -> None:
    assert recall_at_k(retrieved, relevant, k) == 0.0


class TestCollectPerQueryRecalls:
  def test_reranker_improves_recall(self, mocker) -> None:
    mock_conn = MagicMock()
    mock_connect = mocker.patch("src.eval_recall.psycopg.connect")
    mock_connect.return_value.__enter__.return_value = mock_conn
    mocker.patch("src.eval_recall.register_vector")

    golden_set = [
      {"query": "Frage 1", "relevant_docs": ["doc_target"]},
      {"query": "Frage 2", "relevant_docs": ["doc_missing"]}
    ]

    # Bi-encoder finds doc_target on place 6, outside top-5
    def fake_retrieve(query: str, conn, k: int) -> list[dict]:
      return [{"tag": f"doc_{i}", "content": "..."} for i in range(1, 6)] + [
        {"tag": "doc_target", "content": "..."}
      ]

    # Cross-encoder reranker moves doc_target to 1st place
    def fake_rerank(query: str, candidates: list[dict], eval_k: int) -> list[dict]:
      return [{"tag": "doc_target", "content": "..."}] + candidates[:eval_k - 1]

    res = collect_per_query_recalls(
      golden_dataset=golden_set,
      db_url="postgresql://fake",
      retrieve_fn=fake_retrieve,
      rerank_fn=fake_rerank,
      retrieve_k=50,
      eval_k=5,
    )

    assert res.bi_scores == [0.0, 0.0]
    assert res.rerank_scores == [1.0, 0.0]
    assert res.bi_mean == 0.0
    assert res.rerank_mean == 0.5 

  def test_reranker_improves_recall_twice(self, mocker) -> None:
    mock_conn = MagicMock()
    mock_connect = mocker.patch("src.eval_recall.psycopg.connect")
    mock_connect.return_value.__enter__.return_value = mock_connect
    mocker.patch("src.eval_recall.register_vector")

    golden_set: list[dict] = [
      {"query": "Frage 1", "relevant_docs": ["doc_target_1"]},
      {"query": "Frage 2", "relevant_docs": ["doc_target_2"]},
    ]

    def fake_retrieve(query: str, conn, k) -> list[dict]:
      return [{"tag": f"doc-{i}", "content": "..."} for i in range(1, 6)] + [
        {"tag": f"doc_target_{i}", "content": "..."} for i in range(1, 3)
      ]

    def fake_rerank(query: str, candidates: list[dict], k: int) -> None:
      return [{"tag": f"doc_target_{i}", "content": "..."} for i in range(1, 3)] + candidates[:k - 3]

    res = collect_per_query_recalls(
      golden_dataset=golden_set,
      db_url="postgres://fake",
      retrieve_fn=fake_retrieve,
      rerank_fn=fake_rerank,
      retrieve_k=50,
      eval_k=5
    )

    assert res.bi_scores == [0.0, 0.0]
    assert res.rerank_scores == [1.0, 1.0]
    assert res.bi_mean == 0.0
    assert res.rerank_mean == 1.0