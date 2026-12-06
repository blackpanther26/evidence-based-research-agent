
import pytest

from pydantic import ValidationError
from app.schemas import Claim


def test_valid_claim():
    claim = Claim(
        answer="SQLite supports transactions.",
        source_id="doc_001",
        quote="SQLite supports ACID transactions.",
        status="answered",
    )

    assert claim.status == "answered"
    assert claim.source_id == "doc_001"


def test_invalid_answer_type():
    with pytest.raises(ValidationError):
        Claim(
            answer=123,
            source_id="doc_001",
            quote="SQLite supports ACID transactions.",
            status="answered",
        )


def test_invalid_status():
    with pytest.raises(ValidationError):
        Claim(
            answer="SQLite supports transactions.",
            source_id="doc_001",
            quote="SQLite supports ACID transactions.",
            status="maybe",
        )
