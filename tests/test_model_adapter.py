
from unittest.mock import Mock, patch

import httpx
import pytest

from groq import APITimeoutError, APIStatusError

from app.model_adapter import call_with_retry

def make_status_error(status_code: int):
    response = httpx.Response(
        status_code,
        request=httpx.Request(
            "POST", "https://example.com"
        ),
    )

    return APIStatusError(
        f"HTTP {status_code}",
        response=response,
        body=None,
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
    [400, 401, 403, 404, 429]
)
def test_non_retryable_status_error(status_code):
    error = make_status_error(status_code)

    request = Mock(side_effect=error)

    with patch("app.model_adapter.time.sleep") as sleep:
        with pytest.raises(APIStatusError):
            call_with_retry(request)

    assert request.call_count == 1
    sleep.assert_not_called()
