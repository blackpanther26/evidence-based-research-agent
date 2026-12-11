import pytest

from app.schemas import Chunk
from app.retriever import BM25Retriever, tokenize
from pydantic import ValidationError

def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        text=text,
        start_char=0,
        end_char=len(text),
    )


@pytest.fixture
def chunks():
    return [
        make_chunk(
            "sqlite",
            "SQLite supports transactions.",
        ),
        make_chunk(
            "postgresql",
            "PostgreSQL supports concurrent writes.",
        ),
        make_chunk(
            "redis",
            "Redis stores data in memory.",
        ),
    ]


def test_tokenization():
    assert tokenize("PostgreSQL, TRANSACTIONS!") == [
        "postgresql",
        "transactions",
    ]


def test_retrieval_ranking(chunks):
    retriever = BM25Retriever(chunks)

    results = retriever.search(
        "concurrent writes",
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "postgresql"


def test_retrieval_preserves_evidence(chunks):
    retriever = BM25Retriever(chunks)

    results = retriever.search("PostgreSQL")

    assert results[0].chunk == chunks[1]


def test_no_matching_terms(chunks):
    retriever = BM25Retriever(chunks)

    assert retriever.search("quantum entanglement") == []


def test_top_k_exceeds_matches(chunks):
    retriever = BM25Retriever(chunks)

    results = retriever.search("PostgreSQL", top_k=100)

    assert len(results) == 1


@pytest.mark.parametrize("query", ["", "   ", "?!"])
def test_invalid_query(chunks, query):
    retriever = BM25Retriever(chunks)

    with pytest.raises(ValueError):
        retriever.search(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(chunks, top_k):
    retriever = BM25Retriever(chunks)

    with pytest.raises(ValueError):
        retriever.search("SQLite", top_k=top_k)


def test_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever([])


def test_corpus_without_tokens():
    with pytest.raises(ValueError):
        BM25Retriever([
            make_chunk("punctuation", "!!!")
        ])


def test_duplicate_chunk_ids(chunks):
    with pytest.raises(ValueError, match="Duplicate"):
        BM25Retriever([chunks[0], chunks[0]])


def test_matching_nonpositive_score():
    retriever = BM25Retriever([
        make_chunk("sqlite", "SQLite")
    ])

    results = retriever.search("SQLite")

    assert len(results) == 1
    assert results[0].score <= 0


def test_deterministic_tie_breaking():
    retriever = BM25Retriever([
        make_chunk("b", "SQLite"),
        make_chunk("a", "SQLite"),
    ])

    results = retriever.search("SQLite")

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["a", "b"]


def test_index_isolated_from_mutation(chunks):
    retriever = BM25Retriever(chunks)

    original_text = chunks[0].text

    with pytest.raises(
        ValidationError,
        match="frozen_instance",
    ):
        chunks[0].text = "Modified text"

    results = retriever.search("SQLite")

    assert results[0].chunk.text == original_text

    with pytest.raises(
        ValidationError,
        match="frozen_instance",
    ):
        results[0].chunk.text = "Another modification"

    assert (
        retriever.search("SQLite")[0].chunk.text
        == original_text
    )

def test_retriever_owns_chunk_copies(chunks):
    retriever = BM25Retriever(chunks)

    first = retriever.search("SQLite")[0].chunk
    second = retriever.search("SQLite")[0].chunk

    assert first == chunks[0]
    assert first is not chunks[0]

    assert first == second
    assert first is not second
