import base64
import binascii
import datetime as dt
import json
import sys
import time
from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import httpx2
import openai
import pytest
from jinja2 import UndefinedError
from PIL import Image, UnidentifiedImageError

from endpoint_retry import ENDPOINT_RETRY_WINDOW_SECONDS
from prompts import render
from scripts import run_cuwm
from world_models import CUWM, CUWMPrediction
from world_models.backends.openai_text import OpenAITextModel, TruncatedResponseError
from world_models.backends.stable_diffusion_image import StableDiffusionImageModel
from world_models.backends.vllm_omni_image import VLLMOmniImageModel
from world_models.config import build_cuwm, load_cuwm_config

CANDIDATE_ACTION = (
    '{"function": "click", "args": ' '{"control_label": 15, "coordinate": null, "button": "left"}}'
)
GUI_DESCRIPTION = (
    "Click the UI control identified by accessibility control_label 15 "
    "using the left mouse button."
)


def encode_png(size: tuple[int, int], color: str) -> bytes:
    """Encode a solid PNG fixture at explicitly chosen dimensions."""
    buffer = BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def encode_jpeg(size: tuple[int, int], color: str) -> bytes:
    """Encode a solid JPEG fixture to check conversion of non-PNG screenshots."""
    buffer = BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_predict_passes_original_screenshot_through_both_stages() -> None:
    """Keep the original screenshot and ordered transition between both model stages."""
    calls: list[tuple[str, bytes, str]] = []
    system_prompts: list[str] = []

    class TextModel:
        """Lightweight textual transition substitute."""

        def generate(self, screenshot: bytes, prompt: str, *, system_prompt: str) -> str:
            """Record the textual input and return its predicted transition."""
            calls.append(("text", screenshot, prompt))
            system_prompts.append(system_prompt)
            return "Column H would become selected."

    class ImageModel:
        """Lightweight visual transition substitute."""

        def generate(self, screenshot: bytes, prompt: str) -> bytes:
            """Record the visual input and return its predicted screenshot."""
            calls.append(("image", screenshot, prompt))
            return b"predicted screenshot"

    cuwm = CUWM(text_model=TextModel(), image_model=ImageModel())

    prediction = cuwm.predict(
        screenshot=b"original screenshot",
        action=CANDIDATE_ACTION,
        app_name="Microsoft Excel",
        gui_description=GUI_DESCRIPTION,
    )

    assert [call[0] for call in calls] == ["text", "image"]
    assert [call[1] for call in calls] == [b"original screenshot", b"original screenshot"]
    assert CANDIDATE_ACTION in calls[0][2]
    assert GUI_DESCRIPTION in calls[0][2]
    assert "Microsoft Excel" in calls[0][2]
    assert calls[0][2].startswith("Your task is to predict and describe")
    assert "Dropdown / Popout" in calls[0][2]
    assert system_prompts == [""]
    assert calls[1][2] == (
        "Column H would become selected.\n\n"
        "Preserve the layout, text, icons, colors, and all other GUI elements "
        "unrelated to this transition."
    )
    assert isinstance(prediction, CUWMPrediction)
    assert prediction.text_description == "Column H would become selected."
    assert prediction.predicted_screenshot == b"predicted screenshot"


@pytest.fixture
def screenshot() -> bytes:
    """Encode a small screenshot whose dimensions require configured alignment."""
    return encode_png((31, 17), "blue")


@pytest.fixture
def retry_pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record retry delays without sleeping, advancing the clock that bounds retries."""
    pauses: list[float] = []
    start = dt.datetime(2026, 1, 1)

    class RetryClock(dt.datetime):
        """Clock that advances only by the recorded retry delays."""

        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> "RetryClock":
            """Return the start time plus all recorded delays."""
            moment = start + dt.timedelta(seconds=sum(pauses))
            return cls.fromtimestamp(moment.timestamp(), tz)

    monkeypatch.setattr(time, "sleep", pauses.append)
    monkeypatch.setattr("backoff._sync.datetime.datetime", RetryClock)
    return pauses


@pytest.mark.parametrize("served_model", ["text-model", "another-vlm"])
def test_text_model_preserves_caller_prompts_after_transient_failures(
    monkeypatch: pytest.MonkeyPatch,
    screenshot: bytes,
    retry_pauses: list[float],
    served_model: str,
) -> None:
    """Recover after SDK retries while preserving supplied prompts and image dimensions."""
    retry_counts: list[str] = []

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        assert request.url == "https://text.test/v1/chat/completions"
        retry_counts.append(request.headers["x-stainless-retry-count"])
        if len(retry_counts) <= 3:
            return httpx2.Response(503, request=request, json={"error": {"message": "Busy"}})
        body = json.loads(request.read())
        assert body["model"] == served_model
        assert body["messages"][0] == {"role": "system", "content": "Custom domain instruction"}
        content = body["messages"][1]["content"]
        assert content[1] == {"type": "text", "text": "Custom candidate action"}
        image_bytes = base64.b64decode(content[0]["image_url"]["url"].split(",", 1)[1])
        with Image.open(BytesIO(image_bytes)) as image:
            assert image.size == (31, 17)
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "text-response",
                "object": "chat.completion",
                "created": 0,
                "model": "text-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Predicted transition"},
                    }
                ],
            },
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = OpenAITextModel(
        model=served_model, base_url="https://text.test/v1", api_key_env="CUWM_TEST_API_KEY"
    )
    description = model.generate(
        screenshot, "Custom candidate action", system_prompt="Custom domain instruction"
    )
    assert description == "Predicted transition"
    assert retry_counts == ["0", "1", "2", "0"]
    assert len(retry_pauses) == 3


def test_text_model_attaches_several_screenshots_in_order_before_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send the current and next screenshots as the first and second images of one request."""
    current_screenshot = encode_png((31, 17), "blue")
    next_screenshot = encode_jpeg((40, 24), "red")
    image_sizes: list[list[tuple[int, int]]] = []

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        content = json.loads(request.read())["messages"][1]["content"]
        assert [part["type"] for part in content] == ["image_url", "image_url", "text"]
        assert content[2] == {"type": "text", "text": "Describe the transition"}
        sizes = []
        for part in content[:2]:
            header, encoded = part["image_url"]["url"].split(",", 1)
            assert header == "data:image/png;base64"
            with Image.open(BytesIO(base64.b64decode(encoded))) as image:
                assert image.format == "PNG"
                sizes.append(image.size)
        image_sizes.append(sizes)
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "text-response",
                "object": "chat.completion",
                "created": 0,
                "model": "teacher",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": " Labelled transition "},
                    }
                ],
            },
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = OpenAITextModel(
        model="teacher", base_url="https://text.test/v1", api_key_env="CUWM_TEST_API_KEY"
    )
    description = model.generate_from_images(
        [current_screenshot, next_screenshot], "Describe the transition", system_prompt=""
    )
    assert description == "Labelled transition"
    assert image_sizes == [[(31, 17), (40, 24)]]


@pytest.mark.parametrize(
    ("chat_template_kwargs", "expected_kwargs"),
    [(None, None), ({"enable_thinking": False}, {"enable_thinking": False})],
)
def test_text_model_sends_chat_template_kwargs_only_when_configured(
    monkeypatch: pytest.MonkeyPatch,
    screenshot: bytes,
    chat_template_kwargs: dict | None,
    expected_kwargs: dict | None,
) -> None:
    """Send chat template options such as disabled thinking in the request body on request."""
    bodies: list[dict] = []

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        bodies.append(json.loads(request.read()))
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "text-response",
                "object": "chat.completion",
                "created": 0,
                "model": "teacher",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Transition"},
                    }
                ],
            },
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = OpenAITextModel(
        model="teacher",
        base_url="https://text.test/v1",
        api_key_env="CUWM_TEST_API_KEY",
        chat_template_kwargs=chat_template_kwargs,
    )
    model.generate(screenshot, "Describe the transition", system_prompt="")
    assert bodies[0].get("chat_template_kwargs") == expected_kwargs
    assert ("chat_template_kwargs" in bodies[0]) is (expected_kwargs is not None)


def test_stable_diffusion_edits_remotely_and_removes_only_alignment_padding(
    monkeypatch: pytest.MonkeyPatch, screenshot: bytes, retry_pauses: list[float]
) -> None:
    """Recover a remote image edit while preserving image alignment and source dimensions."""
    prediction_buffer = BytesIO()
    Image.new("RGB", (32, 32), color="green").save(prediction_buffer, format="PNG")
    encoded_prediction = base64.b64encode(prediction_buffer.getvalue()).decode("ascii")
    retry_counts: list[str] = []

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        assert request.url == "https://image.test/v1/images/edits"
        retry_counts.append(request.headers["x-stainless-retry-count"])
        if len(retry_counts) <= 3:
            return httpx2.Response(503, request=request, json={"error": {"message": "Busy"}})
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.read()
        )
        fields = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }
        assert fields["model"] == b"mage-edit"
        prompt = fields["prompt"]
        assert isinstance(prompt, bytes)
        instruction, extra_params = prompt.split(b"<sd_cpp_extra_args>")
        assert instruction == b"Caller-provided edit instruction"
        assert extra_params.endswith(b"</sd_cpp_extra_args>")
        assert json.loads(extra_params.removesuffix(b"</sd_cpp_extra_args>")) == {
            "sample_params": {
                "sample_steps": 8,
                "guidance": {"txt_cfg": 2.0, "img_cfg": 2.0},
            },
            "seed": 2026,
        }
        assert fields["size"] == b"32x32"
        assert fields["response_format"] == b"b64_json"
        assert fields["output_format"] == b"png"
        assert set(fields) == {
            "model",
            "image",
            "prompt",
            "size",
            "n",
            "response_format",
            "output_format",
        }
        image_bytes = fields["image"]
        assert isinstance(image_bytes, bytes)
        with Image.open(BytesIO(image_bytes)) as image:
            assert image.size == (32, 32)
            assert image.getpixel((30, 16)) == (0, 0, 255)
            assert image.getpixel((31, 31)) == (255, 255, 255)
        return httpx2.Response(
            200, request=request, json={"created": 0, "data": [{"b64_json": encoded_prediction}]}
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = StableDiffusionImageModel(
        model="mage-edit",
        base_url="https://image.test/v1",
        api_key_env="CUWM_TEST_API_KEY",
        padding_multiple=16,
        steps=8,
        cfg=2.0,
        seed=2026,
    )
    result = model.generate(screenshot, "Caller-provided edit instruction")
    assert retry_counts == ["0", "1", "2", "0"]
    assert len(retry_pauses) == 3
    with Image.open(BytesIO(result)) as prediction:
        assert prediction.size == (31, 17)
        assert prediction.format == "PNG"
        assert prediction.getpixel((30, 16)) == (0, 128, 0)


@pytest.mark.parametrize("response_data", [[], None, [{"url": "https://image.test/result.png"}]])
def test_image_model_rejects_an_api_response_without_inline_image_data(
    monkeypatch: pytest.MonkeyPatch,
    screenshot: bytes,
    response_data: list[dict[str, str]] | None,
) -> None:
    """Reject missing image data instead of returning the unchanged screenshot."""

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        return httpx2.Response(200, request=request, json={"created": 0, "data": response_data})

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = StableDiffusionImageModel(
        model="image-model", base_url="https://image.test/v1", api_key_env="CUWM_TEST_API_KEY"
    )
    with pytest.raises(ValueError, match="no usable image"):
        model.generate(screenshot, "Edit the screenshot")


def test_image_model_stops_retrying_after_the_retry_window(
    monkeypatch: pytest.MonkeyPatch, screenshot: bytes, retry_pauses: list[float]
) -> None:
    """Propagate a persistent 503 once retries have waited out the endpoint retry window."""
    request_count = 0

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        nonlocal request_count
        request_count += 1
        return httpx2.Response(503, request=request, json={"error": {"message": "Unavailable"}})

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = StableDiffusionImageModel(
        model="image-model", base_url="https://image.test/v1", api_key_env="CUWM_TEST_API_KEY"
    )
    with pytest.raises(openai.InternalServerError):
        model.generate(screenshot, "Edit the screenshot")
    assert sum(retry_pauses) == pytest.approx(ENDPOINT_RETRY_WINDOW_SECONDS, abs=60)
    assert request_count == len(retry_pauses) + 1


def test_image_model_does_not_retry_rejected_requests(
    monkeypatch: pytest.MonkeyPatch, screenshot: bytes, retry_pauses: list[float]
) -> None:
    """Propagate a 400 response after one request, because resending it cannot succeed."""
    request_count = 0

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        nonlocal request_count
        request_count += 1
        return httpx2.Response(400, request=request, json={"error": {"message": "Rejected"}})

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = StableDiffusionImageModel(
        model="image-model", base_url="https://image.test/v1", api_key_env="CUWM_TEST_API_KEY"
    )
    with pytest.raises(openai.BadRequestError):
        model.generate(screenshot, "Edit the screenshot")
    assert request_count == 1
    assert retry_pauses == []


@pytest.mark.parametrize(
    "max_size, padding_multiple, uploaded_size, output_size",
    [(None, 1, (31, 17), (31, 17)), (16, 8, (16, 16), (16, 9))],
)
def test_image_model_uses_only_explicit_geometry_and_extensions(
    monkeypatch: pytest.MonkeyPatch,
    screenshot: bytes,
    max_size: int | None,
    padding_multiple: int,
    uploaded_size: tuple[int, int],
    output_size: tuple[int, int],
) -> None:
    """Send another image model without automatic Mage parameters or padding."""
    encoded_prediction = base64.b64encode(encode_png(uploaded_size, "green")).decode("ascii")

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        assert request.url == "https://another-image.test/v1/images/edits"
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.read()
        )
        fields = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }
        assert set(fields) == {
            "model",
            "image",
            "prompt",
            "size",
            "n",
            "response_format",
            "output_format",
        }
        assert fields["model"] == b"another-image-model"
        assert fields["prompt"] == b"Edit this screenshot"
        assert fields["size"] == f"{uploaded_size[0]}x{uploaded_size[1]}".encode()
        assert fields["n"] == b"1"
        assert fields["response_format"] == b"b64_json"
        assert fields["output_format"] == b"png"
        image_bytes = fields["image"]
        assert isinstance(image_bytes, bytes)
        with Image.open(BytesIO(image_bytes)) as image:
            assert image.size == uploaded_size
            assert image.getpixel((output_size[0] - 1, output_size[1] - 1)) == (0, 0, 255)
            if uploaded_size != output_size:
                assert image.getpixel((uploaded_size[0] - 1, uploaded_size[1] - 1)) == (
                    255,
                    255,
                    255,
                )
        return httpx2.Response(
            200, request=request, json={"created": 0, "data": [{"b64_json": encoded_prediction}]}
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = StableDiffusionImageModel(
        model="another-image-model",
        base_url="https://another-image.test/v1",
        api_key_env="CUWM_TEST_API_KEY",
        max_size=max_size,
        padding_multiple=padding_multiple,
    )
    result = model.generate(screenshot, "Edit this screenshot")
    with Image.open(BytesIO(result)) as prediction:
        assert prediction.size == output_size
        assert prediction.format == "PNG"
        assert prediction.getpixel((output_size[0] - 1, output_size[1] - 1)) == (0, 128, 0)


@pytest.mark.parametrize(
    "steps, cfg, seed, expected_params",
    [
        (23, None, None, {"sample_params": {"sample_steps": 23}}),
        (None, 0.0, None, {"sample_params": {"guidance": {"txt_cfg": 0.0, "img_cfg": 0.0}}}),
        (None, None, 0, {"seed": 0}),
    ],
)
def test_stable_diffusion_sends_only_configured_sampling_parameters(
    monkeypatch: pytest.MonkeyPatch,
    screenshot: bytes,
    steps: int | None,
    cfg: float | None,
    seed: int | None,
    expected_params: dict[str, object],
) -> None:
    """Preserve zero values and omit native controls that were not configured."""
    encoded_prediction = base64.b64encode(encode_png((31, 17), "green")).decode("ascii")
    request_count = 0

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        nonlocal request_count
        request_count += 1
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.read()
        )
        fields = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }
        prompt = fields["prompt"]
        assert isinstance(prompt, bytes)
        instruction, extra_params = prompt.split(b"<sd_cpp_extra_args>")
        assert instruction == b"Edit this screenshot"
        assert extra_params.endswith(b"</sd_cpp_extra_args>")
        assert json.loads(extra_params.removesuffix(b"</sd_cpp_extra_args>")) == expected_params
        return httpx2.Response(
            200, request=request, json={"created": 0, "data": [{"b64_json": encoded_prediction}]}
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = StableDiffusionImageModel(
        model="another-image-model",
        base_url="https://image.test/v1",
        api_key_env="CUWM_TEST_API_KEY",
        steps=steps,
        cfg=cfg,
        seed=seed,
    )
    result = model.generate(screenshot, "Edit this screenshot")
    with Image.open(BytesIO(result)) as prediction:
        assert prediction.size == (31, 17)
        assert prediction.format == "PNG"
    assert request_count == 1


@pytest.mark.parametrize("is_text_only", [False, True])
def test_cli_uses_the_configured_mage_request_and_preserves_text_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    screenshot: bytes,
    is_text_only: bool,
) -> None:
    """Build both configured adapters and execute only the requested CLI stages."""
    requested_paths: list[str] = []
    encoded_prediction = base64.b64encode(encode_png((32, 32), "green")).decode("ascii")

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        requested_paths.append(request.url.path)
        if request.url.path == "/v1/chat/completions":
            assert request.url.host == "text.test"
            assert request.headers["authorization"] == "Bearer text-key"
            body = json.loads(request.read())
            assert body["model"] == "qwen3-vl"
            assert body["messages"][0] == {"role": "system", "content": ""}
            prompt = body["messages"][1]["content"][1]["text"]
            assert CANDIDATE_ACTION in prompt
            assert GUI_DESCRIPTION in prompt
            assert "Microsoft Excel" in prompt
            assert prompt.count("Your task is to predict and describe") == 1
            assert (
                "Current UI Screenshot:\n[Current UI screenshot attached as image content]"
                in prompt
            )
            image_url = body["messages"][1]["content"][0]["image_url"]["url"]
            assert image_url.startswith("data:image/png;base64,")
            assert base64.b64decode(image_url.split(",", 1)[1]) == screenshot
            return httpx2.Response(
                200,
                request=request,
                json={
                    "id": "text-response",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "qwen3-vl",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Column H selected."},
                        }
                    ],
                },
            )
        assert request.url == "https://image.test/v1/images/edits"
        assert request.headers["authorization"] == "Bearer image-key"
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.read()
        )
        fields = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }
        assert fields["model"] == b"microsoft/Mage-Flow-Edit-Turbo"
        assert fields["size"] == b"32x32"
        assert fields["response_format"] == b"b64_json"
        assert fields["output_format"] == b"png"
        prompt = fields["prompt"]
        assert isinstance(prompt, bytes)
        assert b"Column H selected." in prompt
        assert b"<sd_cpp_extra_args>" in prompt
        extra_params = prompt.split(b"<sd_cpp_extra_args>", 1)[1]
        assert extra_params.endswith(b"</sd_cpp_extra_args>")
        assert json.loads(extra_params.removesuffix(b"</sd_cpp_extra_args>")) == {
            "sample_params": {
                "sample_steps": 4,
                "guidance": {"txt_cfg": 1.0, "img_cfg": 1.0},
            },
            "seed": 2026,
        }
        assert set(fields) == {
            "model",
            "image",
            "prompt",
            "size",
            "n",
            "response_format",
            "output_format",
        }
        return httpx2.Response(
            200, request=request, json={"created": 0, "data": [{"b64_json": encoded_prediction}]}
        )

    monkeypatch.setenv("OPENAI_BASE_URL", "https://text.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "text-key")
    monkeypatch.setenv("IMAGE_BASE_URL", "https://image.test/v1")
    monkeypatch.setenv("IMAGE_API_KEY", "image-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    screenshot_path = tmp_path / "source.png"
    screenshot_path.write_bytes(screenshot)
    output_dir = tmp_path / "output"
    arguments = [
        "run_cuwm.py",
        "--screenshot",
        str(screenshot_path),
        "--action",
        CANDIDATE_ACTION,
        "--app-name",
        "Microsoft Excel",
        "--gui-description",
        GUI_DESCRIPTION,
        "--config",
        "config/cuwm.toml",
        "--output-dir",
        str(output_dir),
    ]
    if is_text_only:
        arguments.append("--text-only")
    monkeypatch.setattr(sys, "argv", arguments)
    run_cuwm.main()
    assert (output_dir / "transition.txt").read_text() == "Column H selected.\n"
    image_path = output_dir / "predicted_next_state.png"
    if is_text_only:
        assert requested_paths == ["/v1/chat/completions"]
        assert not image_path.exists()
    else:
        assert requested_paths == ["/v1/chat/completions", "/v1/images/edits"]
        with Image.open(image_path) as prediction:
            assert prediction.size == (31, 17)
            assert prediction.format == "PNG"


@pytest.mark.parametrize(
    "encoded_prediction, expected_error",
    [
        ("invalid-base64!", binascii.Error),
        (base64.b64encode(b"not an image").decode("ascii"), UnidentifiedImageError),
        (base64.b64encode(encode_png((32, 32), "green")).decode("ascii"), ValueError),
    ],
)
def test_image_model_rejects_invalid_response_data_without_retrying(
    monkeypatch: pytest.MonkeyPatch,
    screenshot: bytes,
    retry_pauses: list[float],
    encoded_prediction: str,
    expected_error: type[Exception],
) -> None:
    """Reject invalid base64, undecodable images, and unexpected response dimensions."""

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        return httpx2.Response(
            200, request=request, json={"created": 0, "data": [{"b64_json": encoded_prediction}]}
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = StableDiffusionImageModel(
        model="image-model", base_url="https://image.test/v1", api_key_env="CUWM_TEST_API_KEY"
    )
    with pytest.raises(expected_error):
        model.generate(screenshot, "Edit the screenshot")
    assert retry_pauses == []


@pytest.mark.parametrize("max_size, padding_multiple", [(0, 1), (-1, 1), (None, 0), (None, -1)])
def test_image_model_rejects_nonpositive_geometry(
    max_size: int | None, padding_multiple: int
) -> None:
    """Reject invalid client geometry before attempting inference."""
    with pytest.raises(ValueError, match="positive"):
        StableDiffusionImageModel(
            model="image-model", max_size=max_size, padding_multiple=padding_multiple
        )


def test_cli_requires_the_action_description(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Explain a missing action description before loading files or constructing clients."""
    arguments = [
        "run_cuwm.py",
        "--screenshot",
        "missing.png",
        "--action",
        CANDIDATE_ACTION,
        "--app-name",
        "Microsoft Excel",
        "--output-dir",
        "unused-output",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit) as error:
        run_cuwm.main()
    assert error.value.code == 2
    assert "--gui-description" in capsys.readouterr().err


@pytest.mark.parametrize("method_name", ["generate_text_desc", "predict"])
def test_facade_requires_an_explicit_action_description(method_name: str) -> None:
    """Reject an omitted description through both public textual inference entry points."""
    cuwm = CUWM(text_model=Mock(), image_model=Mock())
    method = getattr(cuwm, method_name)
    with pytest.raises(TypeError, match="gui_description"):
        method(b"original screenshot", CANDIDATE_ACTION, app_name="Microsoft Excel")


@pytest.mark.parametrize("method_name", ["generate_text_desc", "predict"])
def test_paper_prompts_require_an_application_name(method_name: str) -> None:
    """Fail through the strict template instead of rendering the paper prompt without it."""
    text_model = Mock()
    cuwm = CUWM(text_model=text_model, image_model=Mock())
    method = getattr(cuwm, method_name)
    with pytest.raises(UndefinedError, match="app_name"):
        method(b"original screenshot", CANDIDATE_ACTION, gui_description=GUI_DESCRIPTION)
    text_model.generate.assert_not_called()


def test_desktop_prompt_set_predicts_without_an_application_name() -> None:
    """Render the cuwm-qwen3vl transition and image prompts when no application is supplied."""
    text_model = Mock()
    text_model.generate.return_value = "Chrome opens."
    image_model = Mock()
    image_model.generate.return_value = b"predicted screenshot"
    cuwm = CUWM(text_model=text_model, image_model=image_model, prompt_set="cuwm-qwen3vl")
    prediction = cuwm.predict(b"screenshot", CANDIDATE_ACTION, gui_description="Open Chrome.")
    transition_prompt = text_model.generate.call_args.args[1]
    assert "World Model assistant for desktop applications" in transition_prompt
    assert "Office" not in transition_prompt
    assert "Open Chrome." in transition_prompt
    assert image_model.generate.call_args.args[1] == render(
        "cuwm/image_preservation.j2", text_description="Chrome opens."
    )
    assert prediction == CUWMPrediction("Chrome opens.", b"predicted screenshot")


def test_desktop_prompt_set_ignores_a_supplied_application_name() -> None:
    """Accept an application name for callers that share code with the paper prompt set."""
    text_model = Mock()
    text_model.generate.return_value = "Chrome opens."
    cuwm = CUWM(text_model=text_model, image_model=Mock(), prompt_set="cuwm-qwen3vl")
    cuwm.generate_text_desc(
        b"screenshot", CANDIDATE_ACTION, gui_description="Open Chrome.", app_name="LibreOffice Calc"
    )
    assert "LibreOffice Calc" not in text_model.generate.call_args.args[1]


@pytest.mark.parametrize("settings, prompt_set", [({}, "cuwm"), ({"prompt_set": "x"}, "x")])
def test_build_cuwm_selects_the_configured_prompt_set(
    monkeypatch: pytest.MonkeyPatch, settings: dict, prompt_set: str
) -> None:
    """Use the paper prompts unless the configuration names another template directory."""
    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    backends = {
        "text_model": {
            "backend": "openai_compatible_text",
            "model": "text-model",
            "base_url": "https://text.test/v1",
            "api_key_env": "CUWM_TEST_API_KEY",
        },
        "image_model": {
            "backend": "stable_diffusion_image",
            "model": "image-model",
            "base_url": "https://image.test/v1",
            "api_key_env": "CUWM_TEST_API_KEY",
        },
    }
    assert build_cuwm(backends | settings)._prompt_set == prompt_set


@pytest.mark.parametrize(
    "num_inference_steps, guidance_scale, seed, expected_fields",
    [
        (4, 1.0, 2026, {"num_inference_steps": b"4", "guidance_scale": b"1.0", "seed": b"2026"}),
        (0, None, None, {"num_inference_steps": b"0"}),
        (None, 0.0, None, {"guidance_scale": b"0.0"}),
        (None, None, 0, {"seed": b"0"}),
        (None, None, None, {}),
    ],
)
def test_vllm_omni_sends_native_sampling_fields_and_removes_padding(
    monkeypatch: pytest.MonkeyPatch,
    screenshot: bytes,
    num_inference_steps: int | None,
    guidance_scale: float | None,
    seed: int | None,
    expected_fields: dict[str, bytes],
) -> None:
    """Send the caller's prompt unchanged with only the configured vLLM-Omni form fields."""
    encoded_prediction = base64.b64encode(encode_png((32, 32), "green")).decode("ascii")
    request_count = 0

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        nonlocal request_count
        request_count += 1
        assert request.url == "https://image.test/v1/images/edits"
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.read()
        )
        fields = {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()
        }
        assert fields["model"] == b"microsoft/Mage-Flow-Edit-Turbo"
        assert fields["prompt"] == b"Edit this screenshot"
        assert fields["size"] == b"32x32"
        assert fields["response_format"] == b"b64_json"
        assert fields["output_format"] == b"png"
        sampling_fields = {name: fields[name] for name in set(fields) & set(expected_fields)}
        assert sampling_fields == expected_fields
        assert set(fields) == {
            "model",
            "image",
            "prompt",
            "size",
            "n",
            "response_format",
            "output_format",
            *expected_fields,
        }
        return httpx2.Response(
            200, request=request, json={"created": 0, "data": [{"b64_json": encoded_prediction}]}
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = VLLMOmniImageModel(
        model="microsoft/Mage-Flow-Edit-Turbo",
        base_url="https://image.test/v1",
        api_key_env="CUWM_TEST_API_KEY",
        padding_multiple=16,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
    )
    result = model.generate(screenshot, "Edit this screenshot")
    with Image.open(BytesIO(result)) as prediction:
        assert prediction.size == (31, 17)
        assert prediction.format == "PNG"
        assert prediction.getpixel((30, 16)) == (0, 128, 0)
    assert request_count == 1


def test_build_cuwm_loads_the_vllm_omni_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build the vLLM-Omni image client with native sampling options from the shipped config."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://text.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("IMAGE_BASE_URL", "https://image.test/v1")
    monkeypatch.setenv("IMAGE_API_KEY", "test-key")
    settings = load_cuwm_config(Path(__file__).parent.parent / "config" / "cuwm-vllm-omni.toml")
    image_model = build_cuwm(settings)._image_model
    assert isinstance(image_model, VLLMOmniImageModel)
    assert image_model.build_edit_request("Edit") == (
        "Edit",
        {"num_inference_steps": 4, "guidance_scale": 1.0, "seed": 2026},
    )


def test_build_cuwm_rejects_an_unknown_image_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail clearly when the visual backend identifier is not registered."""
    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    settings = {
        "text_model": {
            "backend": "openai_compatible_text",
            "model": "text-model",
            "base_url": "https://text.test/v1",
            "api_key_env": "CUWM_TEST_API_KEY",
        },
        "image_model": {"backend": "mage_flow", "model": "image-model"},
    }
    with pytest.raises(ValueError, match="Unsupported CUWM visual backend: 'mage_flow'"):
        build_cuwm(settings)


@pytest.mark.parametrize("repetition_penalty", [None, 1.05])
def test_text_model_sends_the_repetition_penalty_and_rejects_truncation(
    monkeypatch: pytest.MonkeyPatch, screenshot: bytes, repetition_penalty: float | None
) -> None:
    """Pass the optional vLLM penalty and raise a dedicated error for a length stop."""
    bodies: list[dict] = []

    def send_response(
        client: httpx2.Client, request: httpx2.Request, **options: object
    ) -> httpx2.Response:
        bodies.append(json.loads(request.read()))
        return httpx2.Response(
            200,
            request=request,
            json={
                "id": "text-response",
                "object": "chat.completion",
                "created": 0,
                "model": "text-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "The menu opens. " * 64},
                    }
                ],
            },
        )

    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    monkeypatch.setattr(httpx2.Client, "send", send_response)
    model = OpenAITextModel(
        model="text-model",
        max_tokens=64,
        base_url="https://text.test/v1",
        api_key_env="CUWM_TEST_API_KEY",
        repetition_penalty=repetition_penalty,
    )
    with pytest.raises(TruncatedResponseError, match="max_tokens=64"):
        model.generate(screenshot, "Predict", system_prompt="")
    [body] = bodies
    assert body.get("repetition_penalty") == repetition_penalty
    assert body["max_tokens"] == 64


def test_desktop_prompt_set_conditions_only_the_textual_stage_on_a_belief() -> None:
    """Add the belief to the transition prompt and leave the image-editing prompt unchanged."""
    text_model = Mock()
    text_model.generate.return_value = "The table is pasted."
    image_model = Mock()
    image_model.generate.return_value = b"predicted screenshot"
    cuwm = CUWM(text_model=text_model, image_model=image_model, prompt_set="cuwm-qwen3vl")
    belief = '[{"entity": "clipboard", "attribute": "contents", "value": "Cells A1:C10"}]'
    cuwm.predict(b"screenshot", CANDIDATE_ACTION, gui_description="Paste.", belief=belief)
    transition_prompt = text_model.generate.call_args.args[1]
    assert f"Belief About Environment State:\n{belief}\n" in transition_prompt
    assert image_model.generate.call_args.args[1] == render(
        "cuwm/image_preservation.j2", text_description="The table is pasted."
    )


def test_paper_prompt_set_rejects_a_belief() -> None:
    """Fail instead of silently dropping a belief that the paper prompts cannot express."""
    text_model = Mock()
    cuwm = CUWM(text_model=text_model, image_model=Mock())
    with pytest.raises(ValueError, match="belief"):
        cuwm.predict(
            b"screenshot",
            CANDIDATE_ACTION,
            gui_description=GUI_DESCRIPTION,
            app_name="Microsoft Excel",
            belief="[]",
        )
    text_model.generate.assert_not_called()


@pytest.mark.parametrize(
    "lora_scale, expected_lora",
    [
        (None, {"name": "org/adapter", "path": "org/adapter"}),
        (0.5, {"name": "org/adapter", "path": "org/adapter", "scale": 0.5}),
    ],
)
def test_vllm_omni_requests_the_configured_lora_adapter(
    monkeypatch: pytest.MonkeyPatch, lora_scale: float | None, expected_lora: dict
) -> None:
    """Name the adapter in every edit, because vLLM-Omni deactivates adapters otherwise."""
    monkeypatch.setenv("CUWM_TEST_API_KEY", "test-key")
    model = VLLMOmniImageModel(
        model="flux2-klein",
        base_url="https://image.test/v1",
        api_key_env="CUWM_TEST_API_KEY",
        seed=2026,
        lora_path="org/adapter",
        lora_scale=lora_scale,
    )
    prompt, fields = model.build_edit_request("Edit")
    assert prompt == "Edit"
    assert fields["seed"] == 2026
    assert json.loads(str(fields["lora"])) == expected_lora


def test_build_cuwm_loads_the_lora_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Request the text adapter by its served name and the image adapter per edit."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://text.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("IMAGE_BASE_URL", "https://image.test/v1")
    monkeypatch.setenv("IMAGE_API_KEY", "test-key")
    path = Path(__file__).parent.parent / "config" / "cuwm-vllm-omni-lora.toml"
    cuwm = build_cuwm(load_cuwm_config(path))
    assert isinstance(cuwm._text_model, OpenAITextModel)
    assert cuwm._text_model.model == "qwen3-vl-cuwm"
    assert isinstance(cuwm._image_model, VLLMOmniImageModel)
    assert cuwm._image_model.model == "flux2-klein"
    _, fields = cuwm._image_model.build_edit_request("Edit")
    assert json.loads(str(fields["lora"]))["path"] == "PLACEHOLDER/flux2-klein-4b-cuwm-lora"
