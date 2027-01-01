import os
import httpx
import time

from functools import lru_cache
from flashrank import Ranker, RerankRequest


def api_rerank_top_k(
  query: str,
  candidates: list[dict],
  k: int = 5,
  max_retries: int = 3,
  base_delay: float = 1.0,
) -> list[dict]:
  if not candidates:
    return []

  documents = [doc["content"] for doc in candidates]

  for attempt in range(max_retries):
    try:
      resp = httpx.post(
        url="https://openrouter.ai/api/v1/rerank",
        headers={
          "Authorization": f"Bearer {os.getenv("OPENROUTER_API_KEY")}",
          "Content-Type": "application/json"
        },
        json={
          "model": f"{os.getenv("RERANK_MODEL")}",
          "query": query,
          "documents": documents,
          "top-n": k
        },
        timeout=30.0
      )
      resp.raise_for_status()
      results = resp.json()["results"]

      reranked: list[dict] = []
      for item in results:
        doc = candidates[item["index"]].copy()
        doc["rerank_score"] = float(item["relevance_score"])
        reranked.append(doc)

      return reranked

    except httpx.HTTPStatusError as e:
      if e.response.status_code in {429, 500, 502, 503, 504} and attempt < max_retries - 1:
        time.sleep(base_delay * (2 ** attempt))
      else:
        raise

    except httpx.RequestError:
      if attempt < max_retries - 1:
        time.sleep(base_delay * (2 ** attempt))
      else:
        raise

  return []


@lru_cache(maxsize=1)
def get_flashrank_ranker() -> Ranker:
  return Ranker(
    model_name="ms-marco-MiniLM-L-12-v2", 
    cache_dir="/tmp/flashrank",
    max_length=256,
  )


def flashrank_rerank_top_k(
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
    ranker = get_flashrank_ranker()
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
