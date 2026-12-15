import json
import pytest

from pydantic import ValidationError
from app.model_adapter import (
    LLMRequestError,
    LLMResponseError,
)

from unittest.mock import Mock

from app.schemas import (
    Chunk,
    AtomicClaim,
    EvidenceRef,
    ReportDraft,
    SemanticAssessment,
    SemanticVerificationResponse,
)
from app.evidence import EvidenceCollection
from app.model_adapter import StructuredLLM
from app.verifier import verify_citations
from app.semantic_verifier import verify_semantics


@pytest.fixture
def verification_case():

    text = (
        "Atlas permits a maximum of 7 retries. "
        "Atlas is written in Python."
    )

    evidence = EvidenceCollection(
        chunks=[
            Chunk(
                chunk_id="atlas",
                document_id="doc_atlas",
                text=text,
                start_char=0,
                end_char=len(text),
            )
        ],
        query_sources={},
    )

    cases = [
        ("Atlas permits 7 retries.", "7 retries"),
        ("Atlas permits 20 retries.", "20 retries"),
        ("Atlas permits unlimited retries.", "7 retries"),
        ("Atlas costs $50.", "7 retries"),
        ("Atlas is written in Python.", "written in Python"),
    ]

    draft = ReportDraft(
        claims=[
            AtomicClaim(
                statement=statement,
                evidence=[
                    EvidenceRef(
                        source_id="atlas",
                        quote=quote,
                    )
                ],
            )
            for statement, quote in cases
        ],
        limitations=[],
    )

    verdicts = verify_citations(draft, evidence)

    return evidence, verdicts


def make_assessment(
    index,
    status="supported",
    relevant=True,
):

    return SemanticAssessment(
        claim_index=index,
        status=status,
        relevant=relevant,
        reason="Mock semantic assessment.",
    )


def test_verify_semantics():

    text = "Atlas permits a maximum of 7 retries."

    evidence = EvidenceCollection(
        chunks=[
            Chunk(
                chunk_id="atlas",
                document_id="doc_atlas",
                text=text,
                start_char=0,
                end_char=len(text),
            )
        ],
        query_sources={},
    )

    draft = ReportDraft(
        claims=[
            AtomicClaim(
                statement="Atlas permits 7 retries.",
                evidence=[
                    EvidenceRef(
                        source_id="atlas",
                        quote="7 retries",
                    )
                ],
            )
        ],
        limitations=[],
    )

    citation_verdicts = verify_citations(
        draft,
        evidence,
    )

    assessment = SemanticAssessment(
        claim_index=0,
        status="supported",
        relevant=True,
        reason="The source explicitly states the limit.",
    )

    llm = Mock(spec=StructuredLLM)

    llm.generate.return_value = (
        SemanticVerificationResponse(
            verdicts=[assessment],
        )
    )

    result = verify_semantics(
        "How many retries does Atlas permit?",
        citation_verdicts,
        evidence,
        llm,
    )

    assert result == [assessment]

    llm.generate.assert_called_once()


def test_filters_and_orders_verdicts(
    verification_case,
):

    evidence, verdicts = verification_case

    llm = Mock(spec=StructuredLLM)

    assessments = [
        make_assessment(4, relevant=False),
        make_assessment(2, "contradicted"),
        make_assessment(0),
        make_assessment(
            3,
            "insufficient_evidence",
            relevant=False,
        ),
    ]

    llm.generate.return_value = (
        SemanticVerificationResponse(
            verdicts=assessments,
        )
    )

    result = verify_semantics(
        "How many retries does Atlas permit?",
        verdicts,
        evidence,
        llm,
    )

    assert result == [
        assessments[2],
        assessments[1],
        assessments[3],
        assessments[0],
    ]

    llm.generate.assert_called_once()

    payload = json.loads(
        llm.generate.call_args.kwargs["user_prompt"]
    )

    assert [
        check["claim_index"]
        for check in payload["checks"]
    ] == [0, 2, 3, 4]

    assert (
        payload["checks"][0]["evidence"][0]["source_text"]
        == evidence.chunks[0].text
    )


@pytest.mark.parametrize("empty", [True, False])
def test_skips_llm_without_valid_citations(
    verification_case,
    empty,
):

    evidence, verdicts = verification_case

    llm = Mock(spec=StructuredLLM)

    selected = [] if empty else [verdicts[1]]

    result = verify_semantics(
        "Explain Atlas retries",
        selected,
        evidence,
        llm,
    )

    assert result == []

    llm.generate.assert_not_called()


@pytest.mark.parametrize(
    "indices",
    [
        [0, 2, 3],           # Missing index
        [0, 1, 3, 4],        # Unexpected index
        [0, 1, 2, 3, 4],     # Extra index
    ],
)
def test_rejects_incorrect_indices(
    verification_case,
    indices,
):

    evidence, verdicts = verification_case

    llm = Mock(spec=StructuredLLM)

    llm.generate.return_value = (
        SemanticVerificationResponse(
            verdicts=[
                make_assessment(index)
                for index in indices
            ],
        )
    )

    with pytest.raises(LLMResponseError):

        verify_semantics(
            "Explain Atlas retries",
            verdicts,
            evidence,
            llm,
        )


def test_rejects_duplicate_indices():

    with pytest.raises(ValidationError):

        SemanticVerificationResponse(
            verdicts=[
                make_assessment(0),
                make_assessment(0),
            ],
        )


@pytest.mark.parametrize(
    "error_type",
    [
        LLMRequestError,
        LLMResponseError,
    ],
)
def test_propagates_llm_failure(
    verification_case,
    error_type,
):

    evidence, verdicts = verification_case

    llm = Mock(spec=StructuredLLM)

    llm.generate.side_effect = error_type(
        "Simulated verification failure"
    )

    with pytest.raises(error_type):

        verify_semantics(
            "Explain Atlas retries",
            verdicts,
            evidence,
            llm,
        )

    llm.generate.assert_called_once()
