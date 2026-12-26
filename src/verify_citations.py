import json

from pathlib import Path
from pydantic import BaseModel, field_validator

from llm import normalize_string


class Citation(BaseModel):
  doc_id: int
  quote: str


class Request(BaseModel):
  citations: list[Citation]
  context: dict[int, str]

  @field_validator("context", mode="before")
  @classmethod
  def keys_to_int(cls, d: dict[str, str]) -> dict[int, str]:
    if isinstance(d, dict):
      return {int(k): v for k, v in d.items()}
    return d
    

class Resonse(BaseModel):
  all_valid: bool
  invalid_doc_ids: list[int]


def verify_citations(req: Request) -> Resonse:
  citations = req.citations
  context = req.context

  all_valid: bool = True
  invalid_doc_ids: [int] = []

  for cit in citations:
    if cit.doc_id not in context.keys() \
      or not cit.quote or not cit.quote.strip() \
      or normalize_string(cit.quote) not in normalize_string(context[cit.doc_id]):
      all_valid = False
      invalid_doc_ids.append(cit.doc_id)

  return Resonse(
    all_valid=all_valid,
    invalid_doc_ids=invalid_doc_ids
  )


if __name__ == "__main__":
  path = Path("../data/citations.json")

  request = Request.model_validate_json(path.read_text(encoding="utf-8"))

  response = verify_citations(request)
  print(response.model_dump_json(indent=2)) 