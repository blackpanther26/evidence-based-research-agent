
from typing import Literal

from pydantic import BaseModel, ConfigDict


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
