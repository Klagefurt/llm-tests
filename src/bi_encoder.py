import psycopg
import numpy as np

from src.embedder import get_embeddings


def retrieve_top_k(
  query: str, 
  conn: psycopg.Connection, 
  k: int = 50
) -> list[dict]:
  """Get top k with bi-encoder"""

  query_vec = get_embeddings([query])[0]

  with conn.cursor() as cur:
    cur.execute("SET LOCAL hnsw.ef_search = 100;")
    cur.execute(
      """
      SELECT tag, content, 1 - (embedding <=> %s) AS bi_score  
      FROM docs
      ORDER BY embedding <=> %s
      LIMIT %s
      """,
      (query_vec, query_vec, k)
    )
    rows = cur.fetchall()

  return [
    {"tag": row[0], "content": row[1], "bi_score": float(row[2])}
    for row in rows
  ]