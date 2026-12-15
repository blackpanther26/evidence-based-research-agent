from dataclasses import dataclass
from typing import Literal

from app.schemas import (
    ResearchPlan,
    ReportDraft,
    AtomicClaim,
    SemanticAssessment,
)
from app.model_adapter import StructuredLLM
from app.retriever import BM25Retriever
from app.planner import create_plan
from app.semantic_verifier import verify_semantics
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
    "semantic_rejected",
    "partial_support",
    "supported",
]


@dataclass
class ResearchResult:

    question: str
    plan: ResearchPlan
    evidence: EvidenceCollection
    draft: ReportDraft | None
    verdicts: list[ClaimVerdict]
    semantic_assessments: list[SemanticAssessment]

    @property
    def citation_valid_claims(self) -> list[AtomicClaim]:

        return [
            verdict.claim
            for verdict in self.verdicts
            if verdict.citation_valid
        ]

    @property
    def accepted_claim_indices(self) -> set[int]:

        supported_indices = {
            assessment.claim_index
            for assessment in self.semantic_assessments
            if assessment.status == "supported"
            and assessment.relevant
        }

        return {
            verdict.claim_index
            for verdict in self.verdicts
            if verdict.citation_valid
            and verdict.claim_index in supported_indices
        }

    @property
    def accepted_claims(self) -> list[AtomicClaim]:

        accepted = self.accepted_claim_indices

        return [
            verdict.claim
            for verdict in self.verdicts
            if verdict.claim_index in accepted
        ]

    @property
    def rejected_claims(self) -> list[ClaimVerdict]:

        accepted = self.accepted_claim_indices

        return [
            verdict
            for verdict in self.verdicts
            if verdict.claim_index not in accepted
        ]

    @property
    def status(self) -> ResearchStatus:

        if self.draft is None:
            return "no_evidence"

        if not self.draft.claims:
            return "insufficient_evidence"

        if not self.citation_valid_claims:
            return "citations_rejected"

        accepted_count = len(self.accepted_claim_indices)

        if accepted_count == 0:
            return "semantic_rejected"

        if accepted_count == len(self.verdicts):
            return "supported"

        return "partial_support"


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
            semantic_assessments=[],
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

    semantic_assessments = verify_semantics(
        question,
        verdicts,
        evidence,
        llm,
    )

    return ResearchResult(
        question=question,
        plan=plan,
        evidence=evidence,
        draft=draft,
        verdicts=verdicts,
        semantic_assessments=semantic_assessments,
    )
