
import json
from unittest.mock import Mock
import pytest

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

    with pytest.raises(ValidationError):
        extract_claim(
            request,
            client,
            "test-model",
        )

    client.chat.completions.create.assert_called_once()


def test_insufficient_evidence():
    client = Mock()

    fake_response = {
        "answer": "",
        "source_id": "doc_001",
        "quote": "",
        "status": "insufficient_evidence",
    }

    response = Mock()
    choice = Mock()

    choice.finish_reason = "stop"
    choice.message.content = json.dumps(fake_response)

    response.choices = [choice]

    client.chat.completions.create.return_value = response

    request = ResearchInput(
        question="Does SQLite support GPU acceleration?",
        source_id="doc_001",
        passage="SQLite supports ACID transactions.",
    )

    claim = extract_claim(
        request,
        client,
        "test-model",
    )

    assert isinstance(claim, Claim)
    assert claim.status == "insufficient_evidence"
    assert claim.source_id == request.source_id
    assert claim.answer == ""
    assert claim.quote == ""

    client.chat.completions.create.assert_called_once()

def test_extract_claim_rejects_empty_choices():
    client = Mock()

    response = Mock()
    response.choices = []

    client.chat.completions.create.return_value = response

    request = ResearchInput(
        question="Does SQLite support transactions?",
        source_id="doc_001",
        passage="SQLite supports ACID transactions.",
    )

    with pytest.raises(ValueError, match="no choices"):
        extract_claim(request, client, "test-model")

    client.chat.completions.create.assert_called_once()

@pytest.mark.parametrize(
    "finish_reason,content,error_message",
    [
        ("stop", None, "Empty model response"),
        ("stop", "", "Empty model response"),
        ("stop", "   ", "Empty model response"),
        ("length", '{"answer":', "Incomplete generation"),
        ("stop", '{"answer":', "Invalid JSON"),
    ]
)
def test_extract_claim_rejects_bad_output(
    finish_reason, content, error_message
):
    client = Mock()

    choice = Mock()
    choice.finish_reason = finish_reason
    choice.message.content = content

    response = Mock()
    response.choices = [choice]

    client.chat.completions.create.return_value = response

    request = ResearchInput(
        question="Does SQLite support transactions?",
        source_id="doc_001",
        passage="SQLite supports ACID transactions.",
    )

    with pytest.raises(ValueError, match=error_message):
        extract_claim(request, client, "test-model")

    client.chat.completions.create.assert_called_once()
