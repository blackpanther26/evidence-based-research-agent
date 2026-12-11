
import pytest

from pydantic import ValidationError
from app.schemas import Chunk, Claim, Document, ResearchInput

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


def test_valid_document():
    document = Document(
        document_id="doc_001",
        filename="sqlite.txt",
        text="SQLite stores data."
    )

    assert document.document_id == "doc_001"


def test_empty_document_text():
    with pytest.raises(ValidationError):
        Document(
            document_id="doc_001",
            filename="sqlite.txt",
            text=""
        )


def test_valid_chunk():
    chunk = Chunk(
        chunk_id="doc_001:c001",
        document_id="doc_001",
        text="stores",
        start_char=7,
        end_char=13
    )

    assert chunk.end_char - chunk.start_char == 6


@pytest.mark.parametrize(
    "start_char,end_char",
    [
        (-1, 5),
        (7, 7),
        (13, 7),
        (7, 14),
    ]
)
def test_invalid_chunk_offsets(start_char, end_char):
    with pytest.raises(ValidationError):
        Chunk(
            chunk_id="doc_001:c001",
            document_id="doc_001",
            text="stores",
            start_char=start_char,
            end_char=end_char
        )

@pytest.mark.parametrize(
    "field",
    ["question", "source_id", "passage"]
)
@pytest.mark.parametrize("value", ["", "   "])
def test_research_input_rejects_blank_fields(field, value):
    data = {
        "question": "Does SQLite support transactions?",
        "source_id": "doc_001",
        "passage": "SQLite supports ACID transactions.",
    }

    data[field] = value

    with pytest.raises(ValidationError):
        ResearchInput(**data)

@pytest.mark.parametrize(
    "status,answer,quote",
    [
        ("answered", "", "Valid quote"),
        ("answered", "   ", "Valid quote"),
        ("answered", "Valid answer", ""),
        ("answered", "Valid answer", "   "),
        ("insufficient_evidence", "Valid answer", ""),
        ("insufficient_evidence", "", "Valid quote"),
        ("insufficient_evidence", "   ", ""),
    ]
)
def test_claim_rejects_inconsistent_fields(status, answer, quote):
    with pytest.raises(ValidationError):
        Claim(
            answer=answer,
            source_id="doc_001",
            quote=quote,
            status=status,
        )

@pytest.mark.parametrize("source_id", ["", "   "])
def test_claim_rejects_blank_source_id(source_id):
    with pytest.raises(ValidationError):
        Claim(
            answer="Valid answer",
            source_id=source_id,
            quote="Valid quote",
            status="answered",
        )

@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", "different_id"),
        ("filename", "different.txt"),
        ("text", "Modified content"),
    ],
)
def test_document_is_immutable(field, value):
    document = Document(
        document_id="doc_001",
        filename="sqlite.txt",
        text="SQLite stores data.",
    )

    with pytest.raises(
        ValidationError,
        match="frozen_instance",
    ):
        setattr(document, field, value)

@pytest.mark.parametrize(
    "field,value",
    [
        ("chunk_id", "different_id"),
        ("document_id", "different_document"),
        ("text", "banana"),
        ("start_char", 8),
        ("end_char", 14),
    ],
)
def test_chunk_is_immutable(field, value):
    chunk = Chunk(
        chunk_id="doc_001:7:13",
        document_id="doc_001",
        text="stores",
        start_char=7,
        end_char=13,
    )

    with pytest.raises(
        ValidationError,
        match="frozen_instance",
    ):
        setattr(chunk, field, value)
