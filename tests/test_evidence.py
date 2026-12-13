from unittest.mock import Mock, call

import pytest

from app.schemas import (
    Chunk,
    ResearchPlan,
    RetrievalResult,
)
from app.retriever import BM25Retriever
from app.evidence import collect_evidence

def make_result(
    chunk_id: str,
    text: str,
) -> RetrievalResult:

    chunk = Chunk(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        text=text,
        start_char=0,
        end_char=len(text),
    )

    return RetrievalResult(
        chunk=chunk,
        score=1.0,
    )

def test_collect_evidence_deduplicates():

    plan = ResearchPlan(
        subquestions=[
            "SQLite concurrency",
            "PostgreSQL concurrency",
        ]
    )

    a = make_result("a", "SQLite supports transactions.")
    b = make_result("b", "Database concurrency.")
    c = make_result("c", "PostgreSQL supports concurrent writes.")

    retriever = Mock(spec=BM25Retriever)

    retriever.search.side_effect = [
        [a, b],
        [b, c],
    ]

    evidence = collect_evidence(plan, retriever)

    assert evidence.chunks == [
        a.chunk,
        b.chunk,
        c.chunk,
    ]

    assert evidence.query_sources == {
        "SQLite concurrency": ["a", "b"],
        "PostgreSQL concurrency": ["b", "c"],
    }

    assert retriever.search.call_args_list == [
        call("SQLite concurrency", top_k=3),
        call("PostgreSQL concurrency", top_k=3),
    ]


def test_collect_evidence_partial_coverage():

    plan = ResearchPlan(
        subquestions=[
            "SQLite transactions",
            "Deployment requirements",
        ]
    )

    result = make_result(
        "a",
        "SQLite supports transactions.",
    )

    retriever = Mock(spec=BM25Retriever)

    retriever.search.side_effect = [
        [result],
        [],
    ]

    evidence = collect_evidence(plan, retriever)

    assert evidence.chunks == [result.chunk]

    assert evidence.query_sources == {
        "SQLite transactions": ["a"],
        "Deployment requirements": [],
    }


def test_collect_evidence_no_results():

    plan = ResearchPlan(
        subquestions=["Quantum computing"]
    )

    retriever = Mock(spec=BM25Retriever)
    retriever.search.return_value = []

    evidence = collect_evidence(plan, retriever)

    assert evidence.chunks == []

    assert evidence.query_sources == {
        "Quantum computing": []
    }


def test_collect_evidence_propagates_failure():

    plan = ResearchPlan(
        subquestions=["SQLite transactions"]
    )

    retriever = Mock(spec=BM25Retriever)

    retriever.search.side_effect = RuntimeError(
        "Retrieval failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval failed",
    ):
        collect_evidence(plan, retriever)


def test_collect_evidence_with_real_retriever():

    sqlite = make_result(
        "sqlite",
        "SQLite supports transactions.",
    ).chunk

    redis = make_result(
        "redis",
        "Redis stores data in memory.",
    ).chunk

    retriever = BM25Retriever([sqlite, redis])

    plan = ResearchPlan(
        subquestions=["SQLite", "Redis"]
    )

    evidence = collect_evidence(plan, retriever)

    assert evidence.chunks == [sqlite, redis]

    assert evidence.query_sources == {
        "SQLite": ["sqlite"],
        "Redis": ["redis"],
    }
