
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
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
    
class Document(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    text: str = Field(min_length=1)


class Chunk(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)

    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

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
