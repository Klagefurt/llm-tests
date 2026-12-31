import os
os.environ["OMP_NUM_THREADS"] = "4"

from flashrank import Ranker, RerankRequest


ranker = Ranker(
  model_name="ms-marco-MiniLM-L-12-v2", 
  cache_dir="/tmp/flashrank",
  max_length=256,
)

def rerank_top_k_old(
  query: str,
  candidates: list[dict],
  k: int = 5
) -> list[dict]:
  """Reranging candidates with cross-encoder"""
  if not candidates:
    return []

  pairs = [(query, doc["content"]) for doc in candidates]

  scores = reranker.predict(pairs)

  for doc, score in zip(candidates, scores):
    doc["rerank_score"] = float(score)

  reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
  
  return reranked[:k]


def rerank_top_k(
    query: str,
    candidates: list[dict],
    k: int = 5,
) -> list[dict]:
    """Top 50 from bi-encoder to Top-5 with FlashRank (ONNX on CPU)."""
    if not candidates:
        return []

    passages = [
        {
            "id": doc["tag"],
            "text": doc["content"],
            "bi_score": doc.get("bi_score", 0.0),
        }
        for doc in candidates
    ]

    rerank_request = RerankRequest(query=query, passages=passages)
    results = ranker.rerank(rerank_request)

    return [
        {
            "tag": item["id"],
            "content": item["text"],
            "bi_score": item["bi_score"],
            "rerank_score": float(item["score"]),
        }
        for item in results[:k]
    ]