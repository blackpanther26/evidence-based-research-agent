
import time
import math
import logging

logger = logging.getLogger(__name__)

from typing import Protocol, TypeVar

from groq import Groq, APIConnectionError, APIStatusError

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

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

def get_error_code(exc: APIStatusError) -> str | None:

    body = exc.body

    if not isinstance(body, dict):
        return None

    error = body.get("error", body)

    if not isinstance(error, dict):
        return None

    code = error.get("code")

    return code if isinstance(code, str) else None


def get_retry_delay(
    exc: APIStatusError,
) -> float | None:

    if exc.status_code == 429:

        value = exc.response.headers.get("retry-after")

        try:
            delay = float(value)

            if math.isfinite(delay) and delay >= 0:
                return delay

        except (TypeError, ValueError):
            pass

        return 15.0

    if (
        exc.status_code == 400
        and get_error_code(exc) == "json_validate_failed"
    ):
        return RETRY_DELAY

    if exc.status_code in RETRYABLE_STATUS_CODES:
        return RETRY_DELAY

    return None


def call_with_retry(request, *, before_retry=None):

    for attempt in range(MAX_ATTEMPTS):

        try:
            return request()

        except APIConnectionError as exc:

            if attempt == MAX_ATTEMPTS - 1:
                raise

            delay = RETRY_DELAY
            failure = exc

        except APIStatusError as exc:

            if attempt == MAX_ATTEMPTS - 1:
                raise

            delay = get_retry_delay(exc)

            if delay is None:
                raise

            failure = exc

        if before_retry is not None:
            before_retry(delay, failure)

        logger.warning(
            "Attempt %d failed (%s). Retrying in %.2fs.",
            attempt + 1,
            type(failure).__name__,
            delay,
        )

        time.sleep(delay)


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
        max_requests: int = 6,
        max_completion_tokens: int = 4096,
    ):
        self._client = client
        self._model = model
        self._temperature = temperature

        self._max_requests = max_requests
        self._requests_made = 0

        self.prompt_tokens = 0
        self.completion_tokens = 0

        if max_completion_tokens <= 0:
            raise ValueError(
                "Completion token limit must be positive"
            )
        self._max_completion_tokens = max_completion_tokens

        self._deadline = time.monotonic() + 90.0

    def _check_retry_budget(
        self,
        delay: float,
        failure: Exception,
    ) -> None:

        if self._requests_made >= self._max_requests:

            raise LLMRequestError(
                "Research request budget exhausted"
            ) from failure

        remaining = self._deadline - time.monotonic()

        if delay >= remaining:

            raise LLMRequestError(
                "Insufficient time budget for retry"
            ) from failure

    def _request(self, **kwargs):

        remaining = self._deadline - time.monotonic()

        if remaining <= 0:
            raise LLMRequestError(
                "Research time budget exhausted"
            )

        if self._requests_made >= self._max_requests:
            raise LLMRequestError(
                "Research request budget exhausted"
            )

        self._requests_made += 1

        start = time.monotonic()

        try:
            return self._client.chat.completions.create(
                **kwargs,
                timeout=min(30.0, remaining),
            )
        finally:
            logger.info(
                "Model=%s attempt=%d latency=%.2fs",
                self._model,
                self._requests_made,
                time.monotonic() - start,
            )


    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:

        logger.info("Generating %s", schema.__name__)

        try:
            response = call_with_retry(
                lambda: self._request(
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
                    max_completion_tokens=self._max_completion_tokens,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema.__name__.lower(),
                            "strict": True,
                            "schema": schema.model_json_schema(),
                        },
                    },
                ),
                before_retry=self._check_retry_budget,
            )

        except (APIConnectionError, APIStatusError) as exc:
            raise LLMRequestError(
                "Model request failed"
            ) from exc

        if response.usage is not None:
            self.prompt_tokens += response.usage.prompt_tokens
            self.completion_tokens += response.usage.completion_tokens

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
