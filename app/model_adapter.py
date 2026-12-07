
import time

from groq import APIConnectionError, APIStatusError


MAX_ATTEMPTS = 2
RETRY_DELAY = 1.0

RETRYABLE_STATUS_CODES = {
    408, 500, 502, 503, 504 # Request Timeout, Internal Server Error, Bad Gateway, Service Unavailable, Gateway Timeout
}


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
