import httpx2
import openai
import pytest

from endpoint_retry import retry_unavailable_endpoint

REQUEST = httpx2.Request("POST", "http://inference-server/v1/chat/completions")


@pytest.fixture(autouse=True)
def skip_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace retry waits with no-ops."""
    monkeypatch.setattr("backoff._sync.time.sleep", lambda seconds: None)


def test_retries_unavailable_endpoint_until_it_answers() -> None:
    """Keep retrying 503 responses, such as a Modal server starting from zero containers."""
    attempts = []

    @retry_unavailable_endpoint
    def request() -> str:
        attempts.append(1)
        if len(attempts) < 8:
            raise openai.InternalServerError(
                "unavailable", response=httpx2.Response(503, request=REQUEST), body=None
            )
        return "response"

    assert request() == "response"
    assert len(attempts) == 8


def test_does_not_retry_bad_request() -> None:
    """Raise a rejected request at once, because resending it cannot succeed."""
    attempts = []

    @retry_unavailable_endpoint
    def request() -> str:
        attempts.append(1)
        raise openai.BadRequestError(
            "context too long", response=httpx2.Response(400, request=REQUEST), body=None
        )

    with pytest.raises(openai.BadRequestError):
        request()
    assert len(attempts) == 1
