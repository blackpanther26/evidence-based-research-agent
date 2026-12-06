
import json
from unittest.mock import Mock

from pydantic_core import ValidationError

from app.schemas import ResearchInput, Claim
from app.claim_extractor import extract_claim


def test_extract_claim():

    client = Mock()

    fake_response = {
        "answer": "SQLite supports transactions.",
        "source_id": "doc_001",
        "quote": "SQLite supports ACID transactions.",
        "status": "answered",
    }

    response = Mock()
    choice = Mock()

    choice.finish_reason = "stop"
    choice.message.content = json.dumps(fake_response)

    response.choices = [choice]

    client.chat.completions.create.return_value = response

    request = ResearchInput(
        question="Does SQLite support transactions?",
        source_id="doc_001",
        passage="SQLite supports ACID transactions.",
    )

    claim = extract_claim(
        request,
        client,
        "test-model",
    )

    assert isinstance(claim, Claim)
    assert claim.status == "answered"
    assert claim.source_id == "doc_001"

    client.chat.completions.create.assert_called_once()

def test_extract_claim_rejects_invalid_response():
    client = Mock()

    # Simulate a response with an invalid status
    fake_response = {
        "answer": "SQLite supports transactions.",
        "source_id": "doc_001",
        "quote": "SQLite supports ACID transactions.",
        "status": "maybe",  # Invalid status
    }

    response = Mock()
    choice = Mock()

    choice.finish_reason = "stop"
    choice.message.content = json.dumps(fake_response)

    response.choices = [choice]

    client.chat.completions.create.return_value = response

    request = ResearchInput(
        question="Does SQLite support transactions?",
        source_id="doc_001",
        passage="SQLite supports ACID transactions.",
    )

    try:
        extract_claim(
            request,
            client,
            "test-model",
        )
        assert False, "Expected ValidationError was not raised"
    except Exception as e:
        assert isinstance(e, ValueError) or isinstance(e, ValidationError)
