import os

import pytest

from app.config import load_settings
from app.model_adapter import (
    GroqAdapter,
    create_groq_client,
)
from app.schemas import (
    ResearchPlan,
    ReportDraft,
    Chunk,
)
from app.planner import create_plan
from app.evidence import EvidenceCollection
from app.report_generator import generate_report
from app.ingestion import load_documents
from app.chunking import chunk_documents
from app.retriever import BM25Retriever
from app.research import run_research

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM") != "1",
    reason="Live LLM tests are disabled by default",
)

@pytest.fixture(scope="module")
def live_llm():

    settings = load_settings()
    client = create_groq_client(settings)

    try:
        yield GroqAdapter(
            client=client,
            model=settings.groq_model,
        )
    finally:
        client.close()


@pytest.fixture
def evidence():

    passages = {
        "atlas": "Atlas allows 7 retry attempts.",
        "boreal": "Boreal allows 4 retry attempts.",
    }

    chunks = [
        Chunk(
            chunk_id=source_id,
            document_id=f"doc_{source_id}",
            text=text,
            start_char=0,
            end_char=len(text),
        )
        for source_id, text in passages.items()
    ]

    return EvidenceCollection(
        chunks=chunks,
        query_sources={
            "Atlas retries": ["atlas"],
            "Boreal retries": ["boreal"],
        },
    )


def test_live_planner(live_llm):

    plan = create_plan(
        "Compare SQLite and PostgreSQL "
        "in terms of concurrency and deployment.",
        live_llm,
    )

    assert isinstance(plan, ResearchPlan)
    assert 1 <= len(plan.subquestions) <= 3

    print(plan.model_dump_json(indent=2))


def test_live_report_generation(live_llm, evidence):

    draft = generate_report(
        "Compare the maximum retry attempts "
        "allowed by Atlas and Boreal.",
        evidence,
        live_llm,
    )

    assert isinstance(draft, ReportDraft)
    assert draft.claims

    registry = {
        chunk.chunk_id: chunk.text
        for chunk in evidence.chunks
    }

    cited_sources = set()

    for claim in draft.claims:
        for reference in claim.evidence:

            assert reference.source_id in registry

            assert reference.quote in registry[
                reference.source_id
            ]

            cited_sources.add(reference.source_id)

    assert cited_sources == {"atlas", "boreal"}

    print(draft.model_dump_json(indent=2))


def test_live_report_abstention(live_llm, evidence):

    draft = generate_report(
        "What is the monthly subscription "
        "price of Atlas?",
        evidence,
        live_llm,
    )

    assert draft.claims == []
    assert draft.limitations

    print(draft.model_dump_json(indent=2))


def test_live_research_pipeline(
    live_llm,
    tmp_path,
):

    (tmp_path / "atlas.txt").write_text(
        "Atlas allows 7 retry attempts.",
        encoding="utf-8",
    )

    (tmp_path / "boreal.txt").write_text(
        "Boreal allows 4 retry attempts.",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)
    chunks = chunk_documents(documents)

    retriever = BM25Retriever(chunks)

    result = run_research(
        "Compare the retry limits of Atlas and Boreal.",
        retriever,
        live_llm,
    )

    assert result.status == "citations_passed"

    assert result.citation_valid_claims
    assert not result.rejected_claims

    cited_ids = {
        reference.source_id
        for claim in result.citation_valid_claims
        for reference in claim.evidence
    }

    assert cited_ids == {
        chunk.chunk_id
        for chunk in chunks
    }

    for claim in result.citation_valid_claims:
        print(claim.model_dump_json(indent=2))
