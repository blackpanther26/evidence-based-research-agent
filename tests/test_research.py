from unittest import result
from unittest.mock import Mock

import pytest

from app.ingestion import load_documents
from app.chunking import chunk_documents
from app.retriever import BM25Retriever
from app.model_adapter import (
    StructuredLLM,
    LLMRequestError,
    LLMResponseError
)
from app.schemas import (
    ResearchPlan,
    ReportDraft,
    AtomicClaim,
    EvidenceRef,
    SemanticAssessment,
    SemanticVerificationResponse,
)
from app.research import run_research

@pytest.fixture
def corpus(tmp_path):

    (tmp_path / "atlas.txt").write_text(
        "Atlas allows 7 retry attempts.",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)
    chunks = chunk_documents(documents)

    return BM25Retriever(chunks), chunks[0]


def semantic_response(
    index=0,
    status="supported",
    relevant=True,
):

    return SemanticVerificationResponse(
        verdicts=[
            SemanticAssessment(
                claim_index=index,
                status=status,
                relevant=relevant,
                reason="Mock semantic assessment.",
            )
        ]
    )


def test_run_research(corpus):

    retriever, chunk = corpus

    plan = ResearchPlan(
        subquestions=["Atlas retries"]
    )

    draft = ReportDraft(
        claims=[
            AtomicClaim(
                statement="Atlas allows 7 retries.",
                evidence=[
                    EvidenceRef(
                        source_id=chunk.chunk_id,
                        quote="7 retry attempts",
                    )
                ],
            )
        ],
        limitations=[],
    )

    llm = Mock(spec=StructuredLLM)

    llm.generate.side_effect = [
        plan,
        draft,
        semantic_response(),
    ]

    result = run_research(
        "How many retries does Atlas allow?",
        retriever,
        llm,
    )

    assert result.status == "supported"

    assert result.accepted_claims == draft.claims

    assert len(result.semantic_assessments) == 1

    assert result.rejected_claims == []

    assert result.evidence.chunks == [chunk]

    assert llm.generate.call_count == 3


def test_no_evidence_skips_generation(corpus):

    retriever, _ = corpus

    llm = Mock(spec=StructuredLLM)

    llm.generate.return_value = ResearchPlan(
        subquestions=["Quantum entanglement"]
    )

    result = run_research(
        "Explain quantum entanglement",
        retriever,
        llm,
    )

    assert result.status == "no_evidence"
    assert result.draft is None
    assert result.verdicts == []

    llm.generate.assert_called_once()


def test_model_abstention(corpus):

    retriever, _ = corpus

    llm = Mock(spec=StructuredLLM)

    llm.generate.side_effect = [
        ResearchPlan(
            subquestions=["Atlas pricing"]
        ),
        ReportDraft(
            claims=[],
            limitations=["No pricing information."],
        ),
    ]

    result = run_research(
        "What does Atlas cost?",
        retriever,
        llm,
    )

    assert result.status == "insufficient_evidence"
    assert result.draft is not None
    assert result.citation_valid_claims == []
    assert llm.generate.call_count == 2


@pytest.mark.parametrize(
    "include_valid,expected_status",
    [
        (True, "partial_support"),
        (False, "citations_rejected"),
    ],
)
def test_rejected_citations(
    corpus,
    include_valid,
    expected_status,
):

    retriever, chunk = corpus

    valid = AtomicClaim(
        statement="Atlas allows 7 retries.",
        evidence=[
            EvidenceRef(
                source_id=chunk.chunk_id,
                quote="7 retry attempts",
            )
        ],
    )

    invalid = AtomicClaim(
        statement="Atlas allows 10 retries.",
        evidence=[
            EvidenceRef(
                source_id=chunk.chunk_id,
                quote="10 retry attempts",
            )
        ],
    )

    claims = [valid, invalid] if include_valid else [invalid]

    llm = Mock(spec=StructuredLLM)

    responses = [
        ResearchPlan(
            subquestions=["Atlas retries"]
        ),
        ReportDraft(
            claims=claims,
            limitations=[],
        ),
    ]

    if include_valid:
        responses.append(semantic_response())

    llm.generate.side_effect = responses

    result = run_research(
        "Explain Atlas retries",
        retriever,
        llm,
    )

    assert result.status == expected_status

    assert result.citation_valid_claims == (
        [valid] if include_valid else []
    )

    assert len(result.rejected_claims) == 1

    assert result.accepted_claims == (
        [valid] if include_valid else []
    )

    assert llm.generate.call_count == (
        3 if include_valid else 2
    )

    assert result.rejected_claims[0].claim == invalid


def test_research_propagates_provider_failure(corpus):

    retriever, _ = corpus

    llm = Mock(spec=StructuredLLM)

    llm.generate.side_effect = LLMRequestError(
        "Provider unavailable"
    )

    with pytest.raises(LLMRequestError):
        run_research(
            "Explain Atlas retries",
            retriever,
            llm,
        )

    llm.generate.assert_called_once()


@pytest.mark.parametrize(
    "status,relevant,expected_status",
    [
        ("supported", True, "supported"),
        ("supported", False, "semantic_rejected"),
        ("contradicted", True, "semantic_rejected"),
        (
            "insufficient_evidence",
            True,
            "semantic_rejected",
        ),
    ],
)
def test_semantic_acceptance_policy(
    corpus,
    status,
    relevant,
    expected_status,
):

    retriever, chunk = corpus

    claim = AtomicClaim(
        statement="Atlas allows 7 retries.",
        evidence=[
            EvidenceRef(
                source_id=chunk.chunk_id,
                quote="7 retry attempts",
            )
        ],
    )

    llm = Mock(spec=StructuredLLM)

    llm.generate.side_effect = [
        ResearchPlan(
            subquestions=["Atlas retries"]
        ),
        ReportDraft(
            claims=[claim],
            limitations=[],
        ),
        semantic_response(
            status=status,
            relevant=relevant,
        ),
    ]

    result = run_research(
        "How many retries does Atlas allow?",
        retriever,
        llm,
    )

    assert result.status == expected_status

    assert result.citation_valid_claims == [claim]

    if expected_status == "supported":

        assert result.accepted_claims == [claim]
        assert result.rejected_claims == []

    else:

        assert result.accepted_claims == []
        assert len(result.rejected_claims) == 1
        assert result.rejected_claims[0].claim == claim

    assert llm.generate.call_count == 3


@pytest.mark.parametrize(
    "error_type",
    [LLMRequestError, LLMResponseError],
)
def test_semantic_failure_propagates(
    corpus,
    error_type,
):

    retriever, chunk = corpus

    claim = AtomicClaim(
        statement="Atlas allows 7 retries.",
        evidence=[
            EvidenceRef(
                source_id=chunk.chunk_id,
                quote="7 retry attempts",
            )
        ],
    )

    llm = Mock(spec=StructuredLLM)

    llm.generate.side_effect = [
        ResearchPlan(
            subquestions=["Atlas retries"]
        ),
        ReportDraft(
            claims=[claim],
            limitations=[],
        ),
        error_type("Semantic verification failed"),
    ]

    with pytest.raises(error_type):

        run_research(
            "How many retries does Atlas allow?",
            retriever,
            llm,
        )

    assert llm.generate.call_count == 3
