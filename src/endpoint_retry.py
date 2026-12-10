from ssl import SSLError

import backoff
import openai

ENDPOINT_RETRY_INTERVAL_SECONDS = 30
ENDPOINT_RETRY_WINDOW_SECONDS = 1200
UNAVAILABLE_ENDPOINT_ERRORS = (
    SSLError,
    openai.RateLimitError,
    openai.InternalServerError,
    openai.APIConnectionError,
)

retry_unavailable_endpoint = backoff.on_exception(
    backoff.constant,
    UNAVAILABLE_ENDPOINT_ERRORS,
    interval=ENDPOINT_RETRY_INTERVAL_SECONDS,
    max_time=ENDPOINT_RETRY_WINDOW_SECONDS,
)
