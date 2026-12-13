import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.schemas import (
    Chunk,
    EvidenceRef,
    AtomicClaim,
    ReportDraft,
)
from app.evidence import EvidenceCollection
from app.model_adapter import StructuredLLM, LLMResponseError
from app.report_generator import generate_report, SYSTEM_PROMPT


@pytest.fixture
def evidence():

    text = "SQLite permits only one writer."

    chunk = Chunk(
        chunk_id="chunk_a",
        document_id="doc_a",
        text=text,
        start_char=0,
        end_char=len(text),
    )

    return EvidenceCollection(
        chunks=[chunk],
        query_sources={
            "SQLite concurrency": ["chunk_a"],
        },
    )


def test_generate_report(evidence):

    expected = ReportDraft(
        claims=[
            AtomicClaim(
                statement="SQLite allows one writer.",
                evidence=[
                    EvidenceRef(
                        source_id="chunk_a",
                        quote="SQLite permits only one writer.",
                    )
                ],
            )
        ],
        limitations=[],
    )

    llm = Mock(spec=StructuredLLM)
    llm.generate.return_value = expected

    result = generate_report(
        "Explain SQLite concurrency",
        evidence,
        llm,
    )

    assert result == expected

    llm.generate.assert_called_once()

    kwargs = llm.generate.call_args.kwargs # kwargs is a dictionary containing the keyword arguments passed to the generate method of the llm mock object. It allows us to inspect what arguments were used in the call.

    assert kwargs["schema"] is ReportDraft
    assert kwargs["system_prompt"] == SYSTEM_PROMPT

    payload = json.loads(kwargs["user_prompt"])

    assert payload["question"] == "Explain SQLite concurrency"

    assert payload["sources"] == [
        {
            "source_id": "chunk_a",
            "text": "SQLite permits only one writer.",
        }
    ]

    assert payload["query_sources"] == evidence.query_sources


def test_generate_report_rejects_empty_evidence():

    evidence = EvidenceCollection(
        chunks=[],
        query_sources={"SQLite": []},
    )

    llm = Mock(spec=StructuredLLM)

    with pytest.raises(ValueError, match="without evidence"):
        generate_report("Explain SQLite", evidence, llm)

    llm.generate.assert_not_called()


def test_generate_report_propagates_failure(evidence):

    llm = Mock(spec=StructuredLLM)

    llm.generate.side_effect = LLMResponseError(
        "Invalid model response"
    )

    with pytest.raises(LLMResponseError):
        generate_report(
            "Explain SQLite",
            evidence,
            llm,
        )


def test_generate_report_rejects_blank_question(evidence):

    llm = Mock(spec=StructuredLLM)

    with pytest.raises(ValueError, match="blank"):
        generate_report("   ", evidence, llm)

    llm.generate.assert_not_called()


@pytest.mark.parametrize(
    "source_id,quote",
    [
        ("", "Valid quote"),
        ("source_1", ""),
        ("source_1", "   "),
    ],
)
def test_invalid_evidence_reference(source_id, quote):

    with pytest.raises(ValidationError):
        EvidenceRef(
            source_id=source_id,
            quote=quote,
        )


def test_claim_requires_evidence():

    with pytest.raises(ValidationError):
        AtomicClaim(
            statement="SQLite supports transactions.",
            evidence=[],
        )


def test_report_requires_claims_or_limitations():

    with pytest.raises(ValidationError):
        ReportDraft(
            claims=[],
            limitations=[],
        )

def test_report_allows_abstention():

    report = ReportDraft(
        claims=[],
        limitations=["Insufficient evidence."],
    )

    assert report.claims == []


def test_evidence_reference_preserves_quote():

    original = "  SQLite supports transactions.\n"

    reference = EvidenceRef(
        source_id="chunk_a",
        quote=original,
    )

    assert reference.quote == original


def test_report_rejects_too_many_claims():

    claim = AtomicClaim(
        statement="Example claim.",
        evidence=[
            EvidenceRef(
                source_id="chunk_a",
                quote="Example evidence.",
            )
        ],
    )

    with pytest.raises(ValidationError):
        ReportDraft(
            claims=[claim] * 9,
            limitations=[],
        )
