import pytest

from app.schemas import Document, Chunk
from app.chunking import (
    chunk_document,
    chunk_documents,
    validate_chunk,
)


@pytest.fixture
def document():
    return Document(
        document_id="doc_test",
        filename="test.txt",
        text="0123456789ABCDEFGHIJ",
    )

def test_chunk_boundaries(document):
    chunks = chunk_document(
        document,
        chunk_size=8,
        overlap=2,
    )

    assert [
        (c.start_char, c.end_char)
        for c in chunks
    ] == [(0, 8), (6, 14), (12, 20)]

    assert [c.text for c in chunks] == [
        "01234567",
        "6789ABCD",
        "CDEFGHIJ",
    ]

def test_chunk_provenance(document):
    chunks = chunk_document(document, 8, 2)

    for chunk in chunks:
        assert chunk.document_id == document.document_id

        assert chunk.text == document.text[
            chunk.start_char:chunk.end_char
        ]


def test_chunk_ids_are_stable(document):
    first = chunk_document(document, 8, 2)
    second = chunk_document(document, 8, 2)

    assert [c.chunk_id for c in first] == [
        c.chunk_id for c in second
    ]

    assert len({c.chunk_id for c in first}) == len(first)

def test_short_document(document):
    chunks = chunk_document(document, 100, 10)

    assert len(chunks) == 1
    assert chunks[0].text == document.text


@pytest.mark.parametrize(
    "chunk_size,overlap",
    [
        (0, 0),
        (-1, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_invalid_chunk_configuration(
    document, chunk_size, overlap
):
    with pytest.raises(ValueError):
        chunk_document(document, chunk_size, overlap)

def test_rejects_fabricated_chunk(document):
    chunk = Chunk(
        chunk_id="fake_chunk",
        document_id=document.document_id,
        text="banana",
        start_char=0,
        end_char=6,
    )

    with pytest.raises(ValueError, match="does not match"):
        validate_chunk(chunk, document)

def test_rejects_wrong_parent(document):
    chunk = Chunk(
        chunk_id="fake_chunk",
        document_id="wrong_document",
        text=document.text[:6],
        start_char=0,
        end_char=6,
    )

    with pytest.raises(ValueError, match="ID mismatch"):
        validate_chunk(chunk, document)


def test_rejects_out_of_bounds_chunk(document):
    chunk = Chunk(
        chunk_id="fake_chunk",
        document_id=document.document_id,
        text="abcdef",
        start_char=18,
        end_char=24,
    )

    with pytest.raises(ValueError, match="out of bounds"):
        validate_chunk(chunk, document)

def test_preserves_original_characters():
    text = "SQLite  \r\ncafé नमस्ते"

    document = Document(
        document_id="doc_unicode",
        filename="unicode.txt",
        text=text,
    )

    for chunk in chunk_document(document, 8, 2):
        assert chunk.text == text[
            chunk.start_char:chunk.end_char
        ]

def test_chunk_multiple_documents(document):
    second = Document(
        document_id="doc_second",
        filename="second.txt",
        text="Redis stores data.",
    )

    chunks = chunk_documents(
        [document, second],
        chunk_size=100,
        overlap=10,
    )

    assert len(chunks) == 2

    assert [c.document_id for c in chunks] == [
        document.document_id,
        second.document_id,
    ]
