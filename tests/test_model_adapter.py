
from unittest.mock import Mock, patch

import httpx
import pytest

from groq import APITimeoutError, APIStatusError

from pydantic import BaseModel, ConfigDict, ValidationError

from app.model_adapter import (
    call_with_retry,
    GroqAdapter,
    LLMRequestError,
    LLMResponseError,
)

class SampleOutput(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    value: int

def make_model_client(
    content,
    finish_reason="stop",
):
    client = Mock()

    choice = Mock()
    choice.finish_reason = finish_reason
    choice.message.content = content

    client.chat.completions.create.return_value.choices = [
        choice
    ]

    usage = Mock()
    usage.prompt_tokens = 100
    usage.completion_tokens = 50

    client.chat.completions.create.return_value.usage = usage

    return client

def test_adapter_generates_structured_output():
    client = make_model_client('{"value": 42}')

    adapter = GroqAdapter(
        client=client,
        model="test-model",
    )

    result = adapter.generate(
        system_prompt="Return an integer.",
        user_prompt="Return 42.",
        schema=SampleOutput,
    )

    assert isinstance(result, SampleOutput)
    assert result.value == 42

    client.chat.completions.create.assert_called_once()

    kwargs = client.chat.completions.create.call_args.kwargs

    assert kwargs["model"] == "test-model"
    assert kwargs["temperature"] == 0.2

    assert adapter.prompt_tokens == 100
    assert adapter.completion_tokens == 50
    assert kwargs["max_completion_tokens"] == 4096

    assert kwargs["response_format"]["json_schema"]["schema"] == (
        SampleOutput.model_json_schema()
    )


@pytest.mark.parametrize(
    "content",
    [
        '{"value": "42"}',
        '{"value":',
        '{"wrong_field": 42}',
    ],
)
def test_adapter_rejects_invalid_output(content):
    client = make_model_client(content)

    adapter = GroqAdapter(client, "test-model")

    with pytest.raises(LLMResponseError) as exc:
        adapter.generate(
            system_prompt="Return an integer.",
            user_prompt="Return 42.",
            schema=SampleOutput,
        )

    assert isinstance(
        exc.value.__cause__,
        ValidationError,
    )

    client.chat.completions.create.assert_called_once()


def test_adapter_wraps_request_failure():
    client = Mock()

    timeout = APITimeoutError(
        request=httpx.Request(
            "POST",
            "https://example.com",
        )
    )

    client.chat.completions.create.side_effect = timeout

    adapter = GroqAdapter(client, "test-model")

    with patch("app.model_adapter.time.sleep"):
        with pytest.raises(LLMRequestError) as exc:
            adapter.generate(
                system_prompt="Return an integer.",
                user_prompt="Return 42.",
                schema=SampleOutput,
            )

    assert exc.value.__cause__ is timeout

    assert (
        client.chat.completions.create.call_count == 2
    )


def make_status_error(
    status_code: int,
    *,
    body=None,
    headers=None,
):

    response = httpx.Response(
        status_code,
        headers=headers,
        request=httpx.Request(
            "POST",
            "https://example.com",
        ),
    )

    return APIStatusError(
        f"HTTP {status_code}",
        response=response,
        body=body,
    )

def test_immediate_success():
    request = Mock(return_value="Success")

    result = call_with_retry(request)

    assert result == "Success"
    assert request.call_count == 1


def test_timeout_then_success():
    timeout = APITimeoutError(
        request=httpx.Request(
            "POST", "https://example.com"
        )
    )

    request = Mock(
        side_effect=[timeout, "Success"]
    )

    with patch("app.model_adapter.time.sleep") as sleep:
        result = call_with_retry(request)

    assert result == "Success"
    assert request.call_count == 2
    sleep.assert_called_once_with(1.0)


def test_retry_exhaustion():
    timeout = APITimeoutError(
        request=httpx.Request(
            "POST", "https://example.com"
        )
    )

    request = Mock(side_effect=timeout)

    with patch("app.model_adapter.time.sleep") as sleep:
        with pytest.raises(APITimeoutError):
            call_with_retry(request)

    assert request.call_count == 2
    sleep.assert_called_once_with(1.0)

def test_server_error_then_success():
    error = make_status_error(503)

    request = Mock(
        side_effect=[error, "Success"]
    )

    with patch("app.model_adapter.time.sleep") as sleep:
        result = call_with_retry(request)

    assert result == "Success"
    assert request.call_count == 2
    sleep.assert_called_once_with(1.0)

@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404]
)
def test_non_retryable_status_error(status_code):
    error = make_status_error(status_code)

    request = Mock(side_effect=error)

    with patch("app.model_adapter.time.sleep") as sleep:
        with pytest.raises(APIStatusError):
            call_with_retry(request)

    assert request.call_count == 1
    sleep.assert_not_called()


def test_request_budget_exhaustion():

    client = make_model_client('{"value": 42}')

    adapter = GroqAdapter(
        client,
        "test-model",
        max_requests=1,
    )

    kwargs = {
        "system_prompt": "Return an integer.",
        "user_prompt": "Return 42.",
        "schema": SampleOutput,
    }

    adapter.generate(**kwargs)

    with pytest.raises(LLMRequestError):
        adapter.generate(**kwargs)

    assert client.chat.completions.create.call_count == 1


def test_deadline_exhaustion():

    client = make_model_client('{"value": 42}')

    adapter = GroqAdapter(client, "test-model")

    # Simulate an expired deadline.
    adapter._deadline = 0

    with pytest.raises(
        LLMRequestError,
        match="time budget exhausted",
    ):
        adapter.generate(
            system_prompt="Return an integer.",
            user_prompt="Return 42.",
            schema=SampleOutput,
        )

    client.chat.completions.create.assert_not_called()


def test_json_generation_failure_then_success():

    error = make_status_error(
        400,
        body={
            "error": {
                "code": "json_validate_failed"
            }
        },
    )

    request = Mock(
        side_effect=[error, "Success"]
    )

    with patch("app.model_adapter.time.sleep") as sleep:

        result = call_with_retry(request)

    assert result == "Success"
    assert request.call_count == 2
    sleep.assert_called_once_with(1.0)


def test_rate_limit_then_success():

    error = make_status_error(
        429,
        headers={"Retry-After": "10.875"},
    )

    request = Mock(
        side_effect=[error, "Success"]
    )

    with patch("app.model_adapter.time.sleep") as sleep:

        result = call_with_retry(request)

    assert result == "Success"
    assert request.call_count == 2
    sleep.assert_called_once_with(10.875)


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Retry-After": "invalid"},
        {"Retry-After": "-5"},
        {"Retry-After": "nan"},
        {"Retry-After": "inf"},
    ],
)
def test_invalid_retry_after(headers):

    error = make_status_error(
        429,
        headers=headers,
    )

    request = Mock(
        side_effect=[error, "Success"]
    )

    with patch("app.model_adapter.time.sleep") as sleep:

        result = call_with_retry(request)

    assert result == "Success"
    sleep.assert_called_once_with(15.0)


@pytest.mark.parametrize(
    "status_code,body",
    [
        (429, None),
        (
            400,
            {
                "error": {
                    "code": "json_validate_failed"
                }
            },
        ),
    ],
)
def test_recoverable_error_exhaustion(
    status_code,
    body,
):

    error = make_status_error(
        status_code,
        body=body,
    )

    request = Mock(side_effect=error)

    with patch("app.model_adapter.time.sleep") as sleep:

        with pytest.raises(APIStatusError):
            call_with_retry(request)

    assert request.call_count == 2
    sleep.assert_called_once()


def test_retry_exceeds_deadline():

    client = Mock()

    error = make_status_error(
        429,
        headers={"Retry-After": "30"},
    )

    client.chat.completions.create.side_effect = error

    adapter = GroqAdapter(client, "test-model")

    adapter._deadline = 110.0

    with patch(
        "app.model_adapter.time.monotonic",
        return_value=100.0,
    ), patch(
        "app.model_adapter.time.sleep"
    ) as sleep:

        with pytest.raises(
            LLMRequestError,
            match="Insufficient time budget",
        ) as exc:

            adapter.generate(
                system_prompt="Return an integer.",
                user_prompt="Return 42.",
                schema=SampleOutput,
            )

    assert exc.value.__cause__ is error

    assert client.chat.completions.create.call_count == 1

    sleep.assert_not_called()


def test_retry_exceeds_request_budget():

    client = Mock()

    error = make_status_error(
        429,
        headers={"Retry-After": "6"},
    )

    client.chat.completions.create.side_effect = error

    adapter = GroqAdapter(
        client,
        "test-model",
        max_requests=1,
    )

    with patch("app.model_adapter.time.sleep") as sleep:

        with pytest.raises(
            LLMRequestError,
            match="request budget exhausted",
        ) as exc:

            adapter.generate(
                system_prompt="Return an integer.",
                user_prompt="Return 42.",
                schema=SampleOutput,
            )

    assert exc.value.__cause__ is error

    assert client.chat.completions.create.call_count == 1

    sleep.assert_not_called()
