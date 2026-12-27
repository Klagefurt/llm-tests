import psycopg

from datasets import load_dataset, get_dataset_config_names
from collections import defaultdict

from embedder import upload_to_postgres, DB_URL, test_bi_encoder

def create_dataset(
  max_queries: int = 300
) -> tuple[list[tuple[str, str]], list[dict]]:
  corpus_ds = load_dataset("mteb/germanquad-retrieval", "corpus", split="corpus")
  queries_ds = load_dataset("mteb/germanquad-retrieval", "queries", split="queries")
  qrels_ds = load_dataset("mteb/germanquad-retrieval-qrels", "default", split="test")
  """
  print(f"=== CORPUS (всего: {len(corpus_ds)}) ===")
  print(corpus_ds[0])

  print(f"\n=== QUERIES (всего: {len(queries_ds)}) ===")
  print(queries_ds[0])

  print(f"\n=== QRELS (всего: {len(qrels_ds)}) ===")
  print(qrels_ds[0])
  """
  # Just corpus structures as [(_id, text)]
  corpus: list[tuple[str, str]] = [(str(row["_id"]), str(row["text"])) for row in corpus_ds]

  # Queries as dict: {_id: text}
  queries_map: dict[str, str] = {str(row["_id"]): str(row["text"]) for row in queries_ds}

  # Relevant qrels as dict: {query_id: [corpus_id, ...]} 
  relevant_by_query = defaultdict(list)
  for row in qrels_ds:
    if row["score"] > 0:
      relevant_by_query[str(row["query-id"])].append(str(row["corpus-id"]))

  # {Query text : list of doc_ids} which should be found by query to vector db
  eval_dataset = [
    {"query": queries_map[q_id], "relevant_docs": docs}
    for q_id, docs in relevant_by_query.items()
    if q_id in queries_map
  ][:max_queries]

  return (corpus, eval_dataset)

  


if __name__ == "__main__":
  corpus, eval_ds = create_dataset()
  upload_to_postgres(corpus=corpus)

  test_bi_encoder(eval_dataset=eval_ds, db_url=DB_URL)

