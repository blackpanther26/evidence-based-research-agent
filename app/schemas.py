
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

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
