from pydantic import BaseModel


class Ranking(BaseModel):
  doc_id: str
  rank: float


def scaled_rank_fusion(
  rankings: list[list[str]], 
  k: int
) -> list[Ranking]:
  rank_dict: dict[str, float] = {}

  for ranking in rankings:
    for rank, doc_id in enumerate(ranking, start=1):
      rank_dict[doc_id] = rank_dict.get(doc_id, 0.0) + 1 / (k + rank)

  sorted_rank_dict = sorted(rank_dict.items(), key=lambda x: x[1], reverse=True)

  return [Ranking(doc_id=k, rank=round(v, 6)) for k, v in sorted_rank_dict]
