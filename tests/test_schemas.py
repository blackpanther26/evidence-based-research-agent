
import pytest

from pydantic import ValidationError
from app.schemas import Chunk, Claim, Document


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
