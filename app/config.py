import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(repr=False)
    groq_model: str


def load_settings() -> Settings:
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")

    if not api_key or not api_key.strip():
        raise ValueError("GROQ_API_KEY is missing or blank")

    if not model or not model.strip():
        raise ValueError("GROQ_MODEL is missing or blank")

    return Settings(
        groq_api_key=api_key.strip(),
        groq_model=model.strip(),
    )
