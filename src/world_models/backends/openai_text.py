import base64
import logging
from io import BytesIO

from decouple import config
from openai import OpenAI
from openai.types.chat import ChatCompletionContentPartParam, ChatCompletionMessageParam
from PIL import Image

from endpoint_retry import retry_unavailable_endpoint
from experiment_log import ModelRole, SpanType, span

logger = logging.getLogger(__name__)


class TruncatedResponseError(ValueError):
    """Error raised when a text response stops at the `max_tokens` limit."""


class OpenAITextModel:
    """OpenAI-compatible VLM client for caller-provided multimodal prompts.

    Args:
        model: Served VLM identifier, including aliases or fine-tuned checkpoints.
        max_tokens: Maximum number of generated text tokens.
        temperature: Text sampling temperature.
        base_url: Endpoint URL, or OPENAI_BASE_URL from decouple when omitted.
        api_key_env: Environment variable containing the API key.
        timeout: Request timeout in seconds.
        repetition_penalty: vLLM repetition penalty, which stops greedy decoding from looping,
            or None to omit it and keep the server default.
        chat_template_kwargs: Options for the server's chat template, such as
            `{"enable_thinking": False}` for Qwen3.5, or None to send none.
        role: Purpose recorded on every request span, the CUWM textual stage by default.
    """

    def __init__(
        self,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 120.0,
        repetition_penalty: float | None = None,
        chat_template_kwargs: dict | None = None,
        role: ModelRole = ModelRole.CUWM_TEXT,
    ) -> None:
        self.model = model
        self.role = role
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.chat_template_kwargs = chat_template_kwargs
        self.client = OpenAI(
            base_url=base_url if base_url is not None else config("OPENAI_BASE_URL"),
            api_key=config(api_key_env),
            timeout=timeout,
        )

    def generate(self, screenshot: bytes, prompt: str, *, system_prompt: str) -> str:
        """Request text using the supplied prompts and full-resolution screenshot.

        Args:
            screenshot: Encoded image of the current GUI state.
            prompt: User instruction supplied by the caller.
            system_prompt: Domain instructions supplied by the caller.

        Returns:
            Nonempty generated text.
        """
        return self.generate_from_images([screenshot], prompt, system_prompt=system_prompt)

    @retry_unavailable_endpoint
    def generate_from_images(
        self, screenshots: list[bytes], prompt: str, *, system_prompt: str
    ) -> str:
        """Request text using the supplied prompts and full-resolution screenshots in order.

        A response that stops at `max_tokens` raises TruncatedResponseError, so a caller can
        discard that one prediction instead of failing the task.

        Args:
            screenshots: Encoded images attached before the prompt, in the order the prompt
                refers to them.
            prompt: User instruction supplied by the caller.
            system_prompt: Domain instructions supplied by the caller.

        Returns:
            Nonempty generated text.
        """
        content: list[ChatCompletionContentPartParam] = []
        for screenshot in screenshots:
            with Image.open(BytesIO(screenshot)) as image:
                buffer = BytesIO()
                image.save(buffer, format="PNG")
            encoded_image = base64.b64encode(buffer.getvalue()).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded_image}"},
                }
            )
        content.append({"type": "text", "text": prompt})
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        extra_body = {
            name: value
            for name, value in (
                ("repetition_penalty", self.repetition_penalty),
                ("chat_template_kwargs", self.chat_template_kwargs),
            )
            if value is not None
        }
        logger.info("Requesting text from %s", self.model)
        with span(
            "chat_completion",
            SpanType.CHAT_MODEL,
            inputs={
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            }
            | extra_body,
            attributes={"role": self.role},
        ) as completion_span:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                extra_body=extra_body or None,
            )
            completion_span.outputs = response
        if not response.choices:
            raise ValueError("The textual inference endpoint returned no choices.")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise TruncatedResponseError(
                f"The text response stopped at max_tokens={self.max_tokens}."
            )
        text = choice.message.content
        if text is None or not text.strip():
            raise ValueError("The textual inference endpoint returned no usable text.")
        return text.strip()
