import os
import time
import psycopg
import numpy as np

from openai import OpenAI, APIConnectionError, APIStatusError, RateLimitError
from pgvector.psycopg import register_vector

from src.llm import backoff_delays


batch_size = os.getenv("EMBED_BATCH_SIZE")

client = OpenAI(
  base_url=os.getenv("EMBED_BASE_URL"),
  api_key=os.environ.get("OPENROUTER_API_KEY") or "dummy",
  max_retries=0
)


def get_embeddings(
  texts: list[str], 
  max_retries: int = 3, 
  base_delay: float = 1.0,
  max_delay: float = 30.0
) -> np.ndarray:
  """Fetch normalized embeddings from OpenRouter API in a single batch"""
  dim = os.getenv("EMBED_DIM")

  if not texts:
    return np.empty((0, dim), dtype=np.float32)

  embed_model = os.getenv("EMBED_MODEL")
  batch_size = int(os.getenv("EMBED_BATCH_SIZE"))

  delays = backoff_delays(n_attempts=max_retries, base=base_delay, max_delay=max_delay)
  all_vecs: list[np.ndarray] = []

  for start in range(0, len(texts), batch_size):
    batch = texts[start : start + batch_size]

    for attempt in range(max_retries):
      try:
        resp = client.embeddings.create(model=embed_model, input=batch)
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

  db_url = os.getenv("DB_URL")

  with psycopg.connect(db_url) as conn:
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
