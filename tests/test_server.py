import asyncio

import pytest
from fastapi import HTTPException
from selfgraph.errors import ExtractionError

from contractgraph.llm import provider_error_detail
from contractgraph.server import ReviewRequest, review


def test_review_surfaces_provider_errors_as_bad_gateway(monkeypatch):
    async def fail_review(*_args):
        raise ExtractionError("Gemini request was rate limited")

    monkeypatch.setattr("contractgraph.server.review_contract_text", fail_review)
    request = ReviewRequest(
        contract_text="A sample contract clause.",
        question="What does the clause say?",
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(review(request))

    assert error.value.status_code == 502
    assert "Gemini request was rate limited" in error.value.detail


def test_provider_error_detail_preserves_google_quota_message():
    body = [
        {
            "error": {
                "message": "Daily free-tier limit exceeded; retry in 4 hours."
            }
        }
    ]

    assert provider_error_detail(body, "Error code: 429") == (
        "Daily free-tier limit exceeded; retry in 4 hours."
    )
