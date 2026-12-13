import pytest

from app.schemas import (
    Chunk,
    EvidenceRef,
    AtomicClaim,
    ReportDraft,
)
from app.evidence import EvidenceCollection
from app.verifier import verify_citations


@pytest.fixture
def evidence():

    text = "Atlas permits a maximum of 7 retry attempts."

    chunk = Chunk(
        chunk_id="atlas",
        document_id="doc_atlas",
        text=text,
        start_char=0,
        end_char=len(text),
    )

    return EvidenceCollection(
        chunks=[chunk],
        query_sources={
            "Atlas retries": ["atlas"],
        },
    )


def make_draft(
    source_id,
    quote,
    statement="Atlas permits 7 retry attempts.",
):

    return ReportDraft(
        claims=[
            AtomicClaim(
                statement=statement,
                evidence=[
                    EvidenceRef(
                        source_id=source_id,
                        quote=quote,
                    )
                ],
            )
        ],
        limitations=[],
    )


def test_valid_citation(evidence):

    draft = make_draft(
        "atlas",
        "7 retry attempts",
    )

    verdicts = verify_citations(draft, evidence)

    assert len(verdicts) == 1
    assert verdicts[0].citation_valid
    assert verdicts[0].issues == ()
    assert verdicts[0].claim_index == 0


def test_unknown_source(evidence):

    draft = make_draft(
        "nonexistent",
        "7 retry attempts",
    )

    verdicts = verify_citations(draft, evidence)

    assert not verdicts[0].citation_valid

    assert verdicts[0].issues[0].reason == (
        "unknown_source"
    )


@pytest.mark.parametrize(
    "quote",
    [
        "10 retry attempts",
        "7 RETRY ATTEMPTS",
        "7  retry attempts",
    ],
)
def test_invalid_quote(evidence, quote):

    draft = make_draft("atlas", quote)

    verdicts = verify_citations(draft, evidence)

    assert not verdicts[0].citation_valid

    assert verdicts[0].issues[0].reason == (
        "quote_not_found"
    )


def test_partial_acceptance(evidence):

    valid = make_draft(
        "atlas",
        "7 retry attempts",
    ).claims[0]

    invalid = make_draft(
        "atlas",
        "10 retry attempts",
        statement="Atlas permits 10 retry attempts.",
    ).claims[0]

    draft = ReportDraft(
        claims=[valid, invalid],
        limitations=[],
    )

    verdicts = verify_citations(draft, evidence)

    assert len(verdicts) == 2

    assert verdicts[0].citation_valid
    assert not verdicts[1].citation_valid

    assert [v.claim_index for v in verdicts] == [0, 1]


def test_claim_with_mixed_references(evidence):

    claim = AtomicClaim(
        statement="Atlas permits 7 retry attempts.",
        evidence=[
            EvidenceRef(
                source_id="atlas",
                quote="7 retry attempts",
            ),
            EvidenceRef(
                source_id="unknown",
                quote="7 retry attempts",
            ),
        ],
    )

    draft = ReportDraft(
        claims=[claim],
        limitations=[],
    )

    verdicts = verify_citations(draft, evidence)

    assert not verdicts[0].citation_valid
    assert len(verdicts[0].issues) == 1


def test_empty_report(evidence):

    draft = ReportDraft(
        claims=[],
        limitations=["Insufficient evidence."],
    )

    assert verify_citations(draft, evidence) == []


def test_citation_integrity_is_not_semantic_support(
    evidence,
):

    draft = make_draft(
        "atlas",
        "7 retry attempts",
        statement="Atlas permits unlimited retries.",
    )

    verdicts = verify_citations(draft, evidence)

    assert verdicts[0].citation_valid
