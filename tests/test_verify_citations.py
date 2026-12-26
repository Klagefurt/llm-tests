import pytest

from src.verify_citations import verify_citations, Request, Resonse, Citation


def test_verify_citations_basic():
  request = Request(
    citations = [
      Citation(doc_id=1, quote="capital of Australia"),
      Citation(doc_id=23, quote="anything")
      ],
    context={"1": "Cannberra is capital of Australia."}
  )
  response = Resonse(
    all_valid=False,
    invalid_doc_ids=[23]
  )
  assert verify_citations(request) == response
  