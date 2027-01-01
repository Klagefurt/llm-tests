from dataclasses import dataclass
from collections.abc import Callable

import psycopg
from pgvector.psycopg import register_vector


def recall_at_k(
  predicted_tags: list[str], 
  true_tags: list[str], 
  k: int = 5
) -> float:
  """Calculates recall for one call"""
  if k <= 0 or not predicted_tags or not true_tags:
    return 0.0

  top_k_set = set(predicted_tags[:k])
  true_set = set(true_tags)

  return len(top_k_set & true_set) / len(true_set)


@dataclass(frozen=True)
class EvaluationResult():
  bi_scores: list[float]
  rerank_scores: list[float]

  @property
  def bi_mean(self) -> float:
    return sum(self.bi_scores) / len(self.bi_scores) if self.bi_scores else 0.0

  @property
  def rerank_mean(self) -> float:
    return sum(self.rerank_scores) / len(self.rerank_scores) if self.rerank_scores else 0.0


def collect_per_query_recalls(
  golden_dataset: list[dict],
  db_url: str,
  retrieve_fn: Callable[..., list[dict]],
  rerank_fn: Callable[..., list[dict]],
  retrieve_k: int = 50,
  eval_k: int = 5 
) -> EvaluationResult:
  """Calculates recall scores after bi-encoder and reranker"""
  bi_scores: list[float] = []
  rerank_scores: list[float] = []

  with psycopg.connect(db_url) as conn:
    register_vector(conn)

    for item in golden_dataset:
      query: str = item["query"]
      relevant_tags: list[str] = item["relevant_docs"]

      # Bi-encoder
      candidates = retrieve_fn(query, conn, k=retrieve_k)
      bi_tags = [doc["tag"] for doc in candidates]
      bi_scores.append(recall_at_k(bi_tags, relevant_tags, eval_k))

      # Reranker
      reranked = rerank_fn(query, candidates, eval_k)
      rerank_tags = [doc["tag"] for doc in reranked]
      rerank_scores.append(recall_at_k(rerank_tags, relevant_tags, eval_k))

  return EvaluationResult(bi_scores=bi_scores, rerank_scores=rerank_scores)