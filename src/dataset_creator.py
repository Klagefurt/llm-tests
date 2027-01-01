import psycopg
import random
import os

from datasets import load_dataset, get_dataset_config_names
from collections import defaultdict

from src.embedder import upload_to_postgres
from src.test_cascade import test_cascade
from src.eval_recall import collect_per_query_recalls
from src.bi_encoder import retrieve_top_k
from src.cross_encoder import api_rerank_top_k
from src.bootstrap_ci import compute_bootstrap_ci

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


def is_db_populated(db_url: str) -> bool:
  with psycopg.connect(db_url) as conn:
    with conn.cursor() as cur:
      cur.execute("SELECT to_regclass('public.docs');")
      if not cur.fetchone()[0]:
        return False
      cur.execute("SELECT EXISTS(SELECT 1 FROM docs LIMIT 1);")
      return bool(cur.fetchone()[0])


if __name__ == "__main__":
  corpus, eval_ds = create_dataset(max_queries=50)
  db_url = os.getenv("DB_URL")

  if not is_db_populated(db_url=db_url):
    print("Db is empty. Loading docs to PostgreSQL...")
    upload_to_postgres(corpus=corpus)
  else:
    print("Db is ready. Skip loading data.")

  # Lets take random data for golden dataset
  golden_set = random.Random(42).sample(eval_ds, k=50)

  eval_res = collect_per_query_recalls(
    golden_dataset=golden_set,
    db_url=db_url,
    retrieve_fn=retrieve_top_k,
    rerank_fn=api_rerank_top_k,
    retrieve_k=50,
    eval_k=1,
  )

  bi_report = compute_bootstrap_ci(scores=eval_res.bi_scores)
  rr_report = compute_bootstrap_ci(scores=eval_res.rerank_scores)

  print(f"Pairs in golden set: {rr_report.n_samples}")
  print(f"[Bi-Encoder]     Recall@1 = {bi_report.mean:.4f} | 95% CI: [{bi_report.ci_low:.4f}, {bi_report.ci_high:.4f}] | CI width = {bi_report.ci_width:.4f}")
  print(f"[Bi + FlashRank] Recall@1 = {rr_report.mean:.4f} | 95% CI: [{rr_report.ci_low:.4f}, {rr_report.ci_high:.4f}] | CI width = {rr_report.ci_width:.4f}")
  
