
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
import re
class ResearchInput(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    question: str
    source_id: str
    passage: str

    @field_validator("question", "source_id", "passage")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value must not be blank")

        return value

class Claim(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    answer: str
    source_id: str
    quote: str
    status: Literal[
        "answered",
        "insufficient_evidence"
    ]

    @model_validator(mode="after")
    def validate_consistency(self):

        if not self.source_id.strip():
            raise ValueError("Source ID must not be blank")

        if self.status == "answered":

            if not self.answer.strip():
                raise ValueError(
                    "Answered claim requires a nonblank answer"
                )

            if not self.quote.strip():
                raise ValueError(
                    "Answered claim requires a nonblank quote"
                )

        elif self.status == "insufficient_evidence":

            if self.answer != "" or self.quote != "":
                raise ValueError(
                    "Insufficient evidence requires empty answer and quote"
                )

        return self

class Document(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
    )

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    text: str = Field(min_length=1)

    @field_validator("document_id", "filename", "text")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value must not be blank")

        return value

class Chunk(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
    )

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)

    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @field_validator("chunk_id", "document_id", "text")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value must not be blank")

        return value

    @model_validator(mode="after")
    def validate_offsets(self):

        if self.end_char <= self.start_char:
            raise ValueError(
                "end_char must be greater than start_char"
            )

        if self.end_char - self.start_char != len(self.text):
            raise ValueError(
                "Character offsets must match chunk text length"
            )

        return self

class RetrievalResult(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    chunk: Chunk
    score: float = Field(allow_inf_nan=False)

class ResearchPlan(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    subquestions: list[str]

    @field_validator("subquestions")
    @classmethod
    def validate_subquestions(
        cls, queries: list[str]
    ) -> list[str]:

        if not 1 <= len(queries) <= 3:
            raise ValueError(
                "Plan must contain 1 to 3 subquestions"
            )

        seen = set()
        validated = []

        for query in queries:

            query = query.strip()

            if not re.search(r"\w", query):
                raise ValueError(
                    "Subquestion must contain searchable tokens"
                )

            if len(query) > 250:
                raise ValueError(
                    "Subquestion exceeds maximum length"
                )

            normalized = " ".join(
                query.lower().split()
            )

            if normalized in seen:
                raise ValueError(
                    "Duplicate subquestions"
                )

            seen.add(normalized)
            validated.append(query)

        return validated


class EvidenceRef(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    source_id: str
    quote: str

    @field_validator("source_id", "quote")
    @classmethod
    def validate_nonblank(cls, value: str) -> str:

        if not value.strip():
            raise ValueError("Value must not be blank")

        return value

class AtomicClaim(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    statement: str
    evidence: list[EvidenceRef]

    @field_validator("statement")
    @classmethod
    def validate_statement(cls, value: str) -> str:

        if not value.strip():
            raise ValueError("Statement must not be blank")

        return value

    @field_validator("evidence")
    @classmethod
    def validate_evidence(
        cls, value: list[EvidenceRef]
    ) -> list[EvidenceRef]:

        if not 1 <= len(value) <= 3:
            raise ValueError(
                "Claim must contain 1 to 3 evidence references"
            )

        return value

class ReportDraft(BaseModel): # report draft is the output of the model, which is then reviewed by a human to produce a final report

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    claims: list[AtomicClaim] # claims are the answer to the research question, supported by evidence from the retrieved documents
    limitations: list[str] # limitations are human-written notes about the report, not generated by the model

    @field_validator("claims")
    @classmethod
    def validate_claims(
        cls, value: list[AtomicClaim]
    ) -> list[AtomicClaim]:

        if len(value) > 8:
            raise ValueError(
                "Report must contain at most 8 claims"
            )

        return value

    @field_validator("limitations")
    @classmethod
    def validate_limitations(
        cls, value: list[str]
    ) -> list[str]:

        if len(value) > 3:
            raise ValueError("Too many limitations")

        if any(not item.strip() for item in value):
            raise ValueError("Limitations must not be blank")

        return value

    @model_validator(mode="after")
    def validate_consistency(self):

        if not self.claims and not self.limitations:
            raise ValueError(
                "Report without claims requires limitations"
            )

        return self
