from dataclasses import dataclass
from typing import Literal

from app.schemas import (
    ResearchPlan,
    ReportDraft,
    AtomicClaim,
)
from app.model_adapter import StructuredLLM
from app.retriever import BM25Retriever
from app.planner import create_plan
from app.evidence import (
    EvidenceCollection,
    collect_evidence,
)
from app.report_generator import generate_report
from app.verifier import (
    ClaimVerdict,
    verify_citations,
)


ResearchStatus = Literal[
    "no_evidence",
    "insufficient_evidence",
    "citations_rejected",
    "partial_citations",
    "citations_passed",
]


@dataclass
class ResearchResult:

    question: str
    plan: ResearchPlan
    evidence: EvidenceCollection
    draft: ReportDraft | None
    verdicts: list[ClaimVerdict]
    status: ResearchStatus

    @property
    def citation_valid_claims(self) -> list[AtomicClaim]:

        return [
            verdict.claim
            for verdict in self.verdicts
            if verdict.citation_valid
        ]

    @property
    def rejected_claims(self) -> list[ClaimVerdict]:

        return [
            verdict
            for verdict in self.verdicts
            if not verdict.citation_valid
        ]


def run_research(
    question: str,
    retriever: BM25Retriever,
    llm: StructuredLLM,
) -> ResearchResult:

    question = question.strip()

    plan = create_plan(question, llm)

    evidence = collect_evidence(
        plan,
        retriever,
    )

    if not evidence.chunks:

        return ResearchResult(
            question=question,
            plan=plan,
            evidence=evidence,
            draft=None,
            verdicts=[],
            status="no_evidence",
        )

    draft = generate_report(
        question,
        evidence,
        llm,
    )

    verdicts = verify_citations(
        draft,
        evidence,
    )

    valid_count = sum(
        verdict.citation_valid
        for verdict in verdicts
    )

    status: ResearchStatus

    if not draft.claims:
        status = "insufficient_evidence"

    elif valid_count == 0:
        status = "citations_rejected"

    elif valid_count == len(verdicts):
        status = "citations_passed"

    else:
        status = "partial_citations"

    return ResearchResult(
        question=question,
        plan=plan,
        evidence=evidence,
        draft=draft,
        verdicts=verdicts,
        status=status,
    )
