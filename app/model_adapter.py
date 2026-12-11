
import time

from typing import Protocol, TypeVar

from groq import Groq, APIConnectionError, APIStatusError

from pydantic import BaseModel, ValidationError

from app.config import Settings

MAX_ATTEMPTS = 2
RETRY_DELAY = 1.0

RETRYABLE_STATUS_CODES = {
    408, 500, 502, 503, 504 # Request Timeout, Internal Server Error, Bad Gateway, Service Unavailable, Gateway Timeout
}

class LLMError(Exception):
    pass


class LLMRequestError(LLMError):
    pass


class LLMResponseError(LLMError):
    pass

def call_with_retry(request):

    for attempt in range(MAX_ATTEMPTS):

        try:
            return request()

        except APIConnectionError:
            if attempt == MAX_ATTEMPTS - 1:
                raise

        except APIStatusError as exc:
            if exc.status_code not in RETRYABLE_STATUS_CODES:
                raise

            if attempt == MAX_ATTEMPTS - 1:
                raise

        time.sleep(RETRY_DELAY)


T = TypeVar("T", bound=BaseModel)


class StructuredLLM(Protocol):

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        pass

def create_groq_client(settings: Settings) -> Groq:
    return Groq(
        api_key=settings.groq_api_key,
        timeout=30.0,
        max_retries=0,
    )

class GroqAdapter:

    def __init__(
        self,
        client: Groq,
        model: str,
        temperature: float = 0.2,
    ):
        self._client = client
        self._model = model
        self._temperature = temperature

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:

        try:
            response = call_with_retry(
                lambda: self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    temperature=self._temperature,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema.__name__.lower(),
                            "strict": True,
                            "schema": schema.model_json_schema(),
                        },
                    },
                )
            )

        except (APIConnectionError, APIStatusError) as exc:
            raise LLMRequestError(
                "Model request failed"
            ) from exc

        if not response.choices:
            raise LLMResponseError(
                "Model returned no choices"
            )

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise LLMResponseError(
                f"Incomplete generation: {choice.finish_reason}"
            )

        raw_output = choice.message.content

        if raw_output is None or not raw_output.strip():
            raise LLMResponseError(
                "Empty model response"
            )

        try:
            return schema.model_validate_json(raw_output)

        except ValidationError as exc:
            raise LLMResponseError(
                "Model output failed schema validation"
            ) from exc
