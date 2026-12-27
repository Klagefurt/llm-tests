import os
import time
import psycopg
import numpy as np

from openai import OpenAI, APIConnectionError, APIStatusError, RateLimitError
from pgvector.psycopg import register_vector

from llm import backoff_delays


DB_URL = "postgresql://user:password@localhost:5432/rag_db"
BATCH_SIZE = 64
EMBED_MODEL = "baai/bge-m3"
DIM = 1024 # Vector dimension for baai/bge-m3


client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=os.environ.get("OPENROUTER_API_KEY") or "dummy",
  max_retries=0
)


def get_embeddings(
  texts: list[str], 
  batch_size: int = BATCH_SIZE,
  max_retries: int = 3, 
  base_delay: float = 1.0,
  max_delay: float = 30.0
) -> np.ndarray:
  """Fetch normalized embeddings from OpenRouter API in a single batch"""
  if not texts:
    return np.empty((0, DIM), dtype=np.float32)

  delays = backoff_delays(n_attempts=max_retries, base=base_delay, max_delay=max_delay)
  all_vecs: list[np.ndarray] = []

  for start in range(0, len(texts), batch_size):
    batch = texts[start : start + batch_size]

    for attempt in range(max_retries):
      try:
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        sorted_resp_data = sorted(resp.data, key=lambda x: x.index)

        vecs = np.array([item.embedding for item in sorted_resp_data], dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        all_vecs.append(vecs)
        break
      
      except (RateLimitError, APIConnectionError) as e:
        if attempt == max_retries - 1:
          raise
        time.sleep(base_delay * (2**attempt))

      except APIStatusError as e:
        if e.status_code in {500, 502, 503, 504} and attempt < max_retries - 1:
          time.sleep(base_delay * (2**attempt))
        else:
          raise

  return np.vstack(all_vecs)


def upload_to_postgres(
  corpus: list[tuple[str, str]]
) -> None:
  """Vectorizes unique texts, loads to pgvector, builds HNSW index"""
  unique_texts: list[str] = list({text for _, text in corpus})
  vectors: np.ndarray = get_embeddings(unique_texts, batch_size=BATCH_SIZE)
  embeddings_map: dict[str, np.ndarray] = dict(zip(unique_texts, vectors))

  with psycopg.connect(DB_URL) as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)

    conn.execute("DROP TABLE IF EXISTS docs")
    conn.execute(f"""
      CREATE TABLE docs (
        id serial PRIMARY KEY,
        tag text,
        content text,
        embedding vector({DIM})
      )
    """)

    with conn.cursor() as cur:
      with cur.copy("COPY docs (tag, content, embedding) FROM STDIN") as copy:
        for tag, text in corpus:
          copy.write_row((tag, text, embeddings_map[text]))

    # Create HNSW-Index
    conn.execute("CREATE INDEX ON docs USING hnsw (embedding vector_cosine_ops)")
    conn.execute("ANALYZE docs")

  
def retrieve_top(
  query: str, 
  conn: psycopg.Connection, 
  top_count: int = 50
) -> list[dict]:
  query_vec = get_embeddings(texts=[query])[0]

  with conn.cursor() as cur:
    cur.execute("SET LOCAL hnsw.ef_search = 100;")
    cur.execute(
      """
      SELECT tag, content, 1 - (embedding <=> %s) AS bi_score  
      FROM docs
      ORDER BY embedding <=> %s
      LIMIT 50
      """,
      (query_vec, query_vec)
    )
    rows = cur.fetchall()

  return [
    {"tag": row[0], "content": row[1], "bi_score": float(row[2])}
    for row in rows
  ]


def test_bi_encoder(
  eval_dataset: list[dict], 
  db_url: str
) -> None:
    sample = eval_dataset[0]
    query = sample["query"]
    expected_tags = set(sample["relevant_docs"])

    with psycopg.connect(db_url) as conn:
        register_vector(conn)
        results = retrieve_top(query, conn)

    print(f"Query: {query}")
    print(f"Tags we await: {expected_tags}")
    print(f"Candidates found: {len(results)}\n")

    # Top-3 fro visual check
    for rank, doc in enumerate(results[:3], start=1):
        print(f"#{rank} | tag={doc['tag']} | score={doc['bi_score']:.4f}")
        print(f"   Text: {doc['content'][:120]}...\n")

    # Check on which position our result in top-50
    found_ranks = [
        rank for rank, doc in enumerate(results, start=1)
        if doc["tag"] in expected_tags
    ]
    if found_ranks:
        print(f"Success! Doc found on position(s): {found_ranks}")
    else:
        print("There is no such doc in top.")