import psycopg
from pgvector.psycopg import register_vector

from src.bi_encoder import retrieve_top_k
from src.cross_encoder import flashrank_rerank_top_k


def test_cascade(
  eval_dataset: list[dict],
  db_url: str
) -> None:
  sample = eval_dataset[0]
  query = sample['query']
  expected_tags = set(sample['relevant_docs'])

  with psycopg.connect(db_url) as conn:
    register_vector(conn)
    
    # Step 1. Get top 50 candidates from bi-encoder
    result_from_bi_encoder: list[dict] = retrieve_top_k(query=query, conn=conn, k=20)

  print(f"Query: {query}")
  print(f"Tags we await: {expected_tags}")
  print(f"Candidates found: {len(result_from_bi_encoder)}")

  # Numbers of relevant document from we-expect-list we got from bi-encoder 
  bi_ranks = [
    rank for rank, doc in enumerate(result_from_bi_encoder, start=1)
    if doc['tag'] in expected_tags
  ]
  print(f"[Bi-encoder] positions in top-20: {bi_ranks or 'Not found'}")
  for rank, doc in enumerate(result_from_bi_encoder[:5], start=1):
    print(f"  #{rank} | tag={doc['tag']} | bi_score={doc['bi_score']:.4f} | {doc['content'][:80]}...")


  # Step 2. Reranked with cross-encoder: top 20 -> top 5
  reranked = flashrank_rerank_top_k(query=query, candidates=result_from_bi_encoder, k=5)

  rerank_ranks = [
    rank for rank, doc in enumerate(reranked, start=1)
    if doc['tag'] in expected_tags
  ]
  print(f"\n[Cross encoder] positions in top-5: {rerank_ranks or 'Not found'}")
  for rank, doc in enumerate(reranked, start=1):
    print(f"  #{rank} | tag={doc['tag']} | bi_score={doc['bi_score']:.4f} | {doc['content'][:80]}...")




