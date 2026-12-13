from dataclasses import dataclass
from typing import Literal

from app.schemas import AtomicClaim, ReportDraft
from app.evidence import EvidenceCollection


@dataclass(frozen=True)
class CitationIssue:

    source_id: str
    reason: Literal[
        "unknown_source",
        "quote_not_found",
    ]


@dataclass(frozen=True)
class ClaimVerdict:

    claim_index: int
    claim: AtomicClaim
    issues: tuple[CitationIssue, ...]

    @property
    def citation_valid(self) -> bool:
        return not self.issues


def verify_citations(
    draft: ReportDraft,
    evidence: EvidenceCollection,
) -> list[ClaimVerdict]:

    registry = {
        chunk.chunk_id: chunk.text
        for chunk in evidence.chunks
    }

    verdicts: list[ClaimVerdict] = []

    for index, claim in enumerate(draft.claims):

        issues: list[CitationIssue] = []

        for reference in claim.evidence:

            if reference.source_id not in registry:

                issues.append(
                    CitationIssue(
                        source_id=reference.source_id,
                        reason="unknown_source",
                    )
                )

                continue

            source_text = registry[
                reference.source_id
            ]

            if reference.quote not in source_text:

                issues.append(
                    CitationIssue(
                        source_id=reference.source_id,
                        reason="quote_not_found",
                    )
                )

        verdicts.append(
            ClaimVerdict(
                claim_index=index,
                claim=claim,
                issues=tuple(issues),
            )
        )

    return verdicts
