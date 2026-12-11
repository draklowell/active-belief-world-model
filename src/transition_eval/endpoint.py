import asyncio
import base64
import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from decouple import config
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from endpoint_retry import retry_unavailable_endpoint
from transition_eval.config import EndpointSettings


@dataclass(frozen=True)
class Completion:
    """Generated text with the metadata needed to count failures and cost.

    Attributes:
        text: Generated text, stripped, possibly empty.
        finish_reason: Reason the server stopped generating, such as `stop` or `length`.
        prompt_tokens: Number of prompt tokens, image tokens included.
        completion_tokens: Number of generated tokens.
    """

    text: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int

    @property
    def is_truncated(self) -> bool:
        """Whether generation stopped at the token limit."""
        return self.finish_reason == "length"


def build_image_part(png: bytes) -> dict:
    """Wrap PNG bytes as an OpenAI chat image content part.

    Args:
        png: PNG-encoded image.

    Returns:
        Content part referencing the image as a data URL.
    """
    encoded = base64.b64encode(png).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}


def build_text_part(text: str) -> dict:
    """Wrap text as an OpenAI chat text content part.

    Args:
        text: Text of the part.

    Returns:
        Text content part.
    """
    return {"type": "text", "text": text}


def build_messages(parts: list[dict], system_prompt: str = "") -> list[dict]:
    """Build the system and user messages that the project's text clients send.

    Args:
        parts: User content parts in order.
        system_prompt: System message text.

    Returns:
        Chat messages with a system message and one user message.
    """
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": parts}]


class ChatEndpoint:
    """OpenAI-compatible chat endpoint that bounds the number of requests in flight.

    The URL and key are read through decouple from the variables the settings name. Requests
    that find the endpoint unavailable are retried as in the rest of the project.

    Args:
        settings: Model and request options.
        concurrency: Maximum number of requests in flight.
        seed: Sampler seed sent with every request.
    """

    def __init__(self, settings: EndpointSettings, concurrency: int, seed: int) -> None:
        self.settings = settings
        self.seed = seed
        self.client = AsyncOpenAI(
            base_url=config(settings.base_url_env),
            api_key=config(settings.api_key_env),
            timeout=settings.timeout,
        )
        self.slots = asyncio.Semaphore(concurrency)

    @retry_unavailable_endpoint
    async def complete(self, messages: list[dict]) -> Completion:
        """Request one completion.

        Args:
            messages: Chat messages in OpenAI format.

        Returns:
            Generated text and its metadata; a truncated or empty response is returned as is.
        """
        extra_body = {
            name: value
            for name, value in (
                ("repetition_penalty", self.settings.repetition_penalty),
                ("chat_template_kwargs", self.settings.chat_template_kwargs),
            )
            if value is not None
        }
        async with self.slots:
            response = await self.client.chat.completions.create(
                model=self.settings.model,
                messages=cast(list[ChatCompletionMessageParam], messages),
                max_tokens=self.settings.max_tokens,
                temperature=self.settings.temperature,
                seed=self.seed,
                extra_body=extra_body or None,
            )
        choice = response.choices[0]
        usage = response.usage
        return Completion(
            text=(choice.message.content or "").strip(),
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )


class ReplayTextModel:
    """Blocking multimodal text model for the belief tracker, backed by a ChatEndpoint.

    The tracker calls it from a worker thread while the endpoint's requests run on the event
    loop. Unlike the online client, truncated and empty responses are returned to the tracker,
    whose parser then keeps the prior belief, and every request is recorded in `calls`.

    Attributes:
        calls: Metadata of the requests made since the last `drain_calls`.

    Args:
        endpoint: Endpoint serving the tracker model.
        loop: Event loop running the endpoint's requests.
    """

    def __init__(self, endpoint: ChatEndpoint, loop: asyncio.AbstractEventLoop) -> None:
        self.endpoint = endpoint
        self.loop = loop
        self.calls: list[dict] = []

    def generate_from_images(
        self, screenshots: list[bytes], prompt: str, *, system_prompt: str
    ) -> str:
        """Generate text from screenshots attached in order before the prompt.

        Args:
            screenshots: PNG images in the order the prompt refers to them.
            prompt: User instruction prepared by the belief tracker.
            system_prompt: System instructions prepared by the belief tracker.

        Returns:
            Generated text, possibly truncated or empty.
        """
        parts = [*map(build_image_part, screenshots), build_text_part(prompt)]
        request = self.endpoint.complete(build_messages(parts, system_prompt))
        completion = asyncio.run_coroutine_threadsafe(request, self.loop).result()
        self.calls.append(
            {key: value for key, value in asdict(completion).items() if key != "text"}
        )
        return completion.text

    def drain_calls(self) -> list[dict]:
        """Return and forget the request metadata recorded so far.

        Returns:
            Finish reason and token counts of each request in order.
        """
        calls, self.calls = self.calls, []
        return calls


def read_jsonl(path: Path) -> list[dict]:
    """Read the records of a JSON Lines file.

    Args:
        path: JSON Lines file, which may not exist yet.

    Returns:
        Records in file order, empty when the file does not exist.
    """
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as records_file:
        return [json.loads(line) for line in records_file if line.strip()]


class JsonlWriter:
    """Append-only JSON Lines writer that flushes every record, safe across threads.

    Args:
        path: Destination file, created with its parent directories.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()

    def append(self, record: dict) -> None:
        """Append one record and flush it to disk.

        Args:
            record: JSON-compatible record.
        """
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.lock, self.path.open("a", encoding="utf-8") as records_file:
            records_file.write(line)
