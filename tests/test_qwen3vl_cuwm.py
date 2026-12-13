import base64
import json
import re
import tomllib
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from jinja2 import UndefinedError
from jsonschema import Draft202012Validator
from PIL import Image

from agents import qwen3vl_cuwm
from agents.base import Agent
from agents.qwen3vl_common import build_computer_use_tool
from agents.qwen3vl_cuwm import Qwen3VLCUWMAgent, build_option_schema
from belief.tracker import BeliefTracker
from experiment_log import ExperimentLog
from prompts import render
from world_models import CUWM
from world_models.backends.openai_text import OpenAITextModel, TruncatedResponseError
from world_models.backends.vllm_omni_image import VLLMOmniImageModel

CANDIDATES = [
    {
        "thoughts": "The Chrome icon starts the browser.",
        "action": "Click the Chrome icon.",
        "tool_call": {"name": "left_click", "arguments": {"coordinate": [500, 500]}},
    },
    {
        "thoughts": "The task may already be complete.",
        "action": "Report that the task is completed.",
        "tool_call": {"name": "terminate", "arguments": {"status": "success"}},
    },
]


def encode_png(size: tuple[int, int], color: str) -> bytes:
    """Encode a solid PNG fixture at explicitly chosen dimensions."""
    buffer = BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def completion(content: str) -> MagicMock:
    """Build a chat completion substitute returning the given content."""
    return MagicMock(choices=[MagicMock(message=MagicMock(content=content))])


def count_images(message: dict) -> int:
    """Count image parts in one chat message."""
    return sum(part["type"] == "image_url" for part in message["content"])


class TextModel:
    """Textual transition substitute recording the CUWM prompts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.screenshots: list[bytes] = []
        self.truncated_calls: set[int] = set()

    def generate(self, screenshot: bytes, prompt: str, *, system_prompt: str) -> str:
        """Record the request and return a numbered transition, or stop at the token limit."""
        self.prompts.append(prompt)
        self.screenshots.append(screenshot)
        if len(self.prompts) in self.truncated_calls:
            raise TruncatedResponseError("The text response stopped at max_tokens=1024.")
        return f"Transition {len(self.prompts)}"


class ImageModel:
    """Visual transition substitute returning a green screenshot of the input size."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, screenshot: bytes, prompt: str) -> bytes:
        """Record the request and return a predicted screenshot."""
        self.prompts.append(prompt)
        with Image.open(BytesIO(screenshot)) as image:
            return encode_png(image.size, "green")


@pytest.fixture
def world_model_backends() -> tuple[TextModel, ImageModel]:
    """Provide recording world-model backends."""
    return TextModel(), ImageModel()


@pytest.fixture
def agent_config() -> dict:
    """Request two candidates and one step of history."""
    return {"num_options": 2, "history_n": 1}


@pytest.fixture
def agent(
    monkeypatch: pytest.MonkeyPatch,
    world_model_backends: tuple[TextModel, ImageModel],
    agent_config: dict,
) -> Qwen3VLCUWMAgent:
    """Build the agent with a recording CUWM instead of remote clients."""
    text_model, image_model = world_model_backends
    loaded_paths: list[str] = []
    built_settings: list[dict] = []

    def load_settings(path: str) -> dict:
        """Record the configuration path and return paper prompt settings."""
        loaded_paths.append(path)
        return {"text_model": {}, "image_model": {}, "prompt_set": "cuwm"}

    def build_world_model(settings: dict) -> CUWM:
        """Record the settings and compose recording backends with the requested prompts."""
        built_settings.append(settings)
        return CUWM(text_model, image_model, prompt_set=settings["prompt_set"])

    monkeypatch.setenv("OPENAI_BASE_URL", "https://text.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "text-key")
    monkeypatch.setattr(qwen3vl_cuwm, "load_cuwm_config", load_settings)
    monkeypatch.setattr(qwen3vl_cuwm, "build_cuwm", build_world_model)
    built_agent = Qwen3VLCUWMAgent(agent_config)
    if agent_config.get("selection_input", "image") in ("actions", "none"):
        assert loaded_paths == built_settings == []
    else:
        assert loaded_paths == ["config/cuwm.toml"]
        assert built_settings == [
            {"text_model": {}, "image_model": {}, "prompt_set": "cuwm-qwen3vl"}
        ]
    return built_agent


@pytest.fixture
def computer_use_tool() -> dict:
    """Render the relative-coordinate `computer_use` tool definition."""
    return build_computer_use_tool("relative", 1000, 1000, allow_scroll_path=True)


@pytest.fixture
def observation() -> dict:
    """Provide a square screenshot observation."""
    return {"screenshot": encode_png((1000, 1000), "white")}


def test_agent_implements_the_benchmark_protocol(agent: Qwen3VLCUWMAgent) -> None:
    """Expose the screenshot and PyAutoGUI interface expected by the benchmark."""
    assert isinstance(agent, Agent)
    assert agent.action_space == "pyautogui"
    assert agent.observation_type == "screenshot"
    assert agent.num_options == 2
    assert agent.history_n == 1
    assert agent.actions == []
    assert agent.screenshots == []


PROMPT_CONTEXTS = {
    "action_option_generation": {
        "instruction": "<g>",
        "actions": {"type": "function"},
        "num_options": 2,
        "belief": None,
    },
    "action_selection": {
        "instruction": "<g>",
        "num_options": 2,
        "belief": None,
        "selection_input": "image",
    },
}


@pytest.mark.parametrize("has_history", [True, False])
@pytest.mark.parametrize("name", PROMPT_CONTEXTS)
def test_system_prompts_require_every_variable(name: str, has_history: bool) -> None:
    """Render only with explicit context and reject any missing variable."""
    context = PROMPT_CONTEXTS[name] | {"has_history": has_history}
    prompt = render(f"cuwm-qwen3vl/{name}.j2", **context)
    assert "Office" not in prompt
    assert "control_label" not in prompt
    assert "<g>" in prompt
    assert ("previous step" in prompt.lower()) is has_history
    for missing in context:
        expected_error = (
            (TypeError, "StrictUndefined") if missing == "actions" else (UndefinedError, missing)
        )
        with pytest.raises(expected_error[0], match=expected_error[1]):
            render(
                f"cuwm-qwen3vl/{name}.j2",
                **{key: value for key, value in context.items() if key != missing},
            )


@pytest.mark.parametrize("has_history", [True, False])
def test_generation_prompt_examples_are_valid_tool_calls(has_history: bool) -> None:
    """Show only tool calls named after actions of the Qwen3-VL action space."""
    prompt = render(
        "cuwm-qwen3vl/action_option_generation.j2",
        has_history=has_history,
        **PROMPT_CONTEXTS["action_option_generation"],
    )
    examples = [
        json.loads(example)
        for example in re.findall(
            r"```json\n(.*?)\n```", prompt.split("Task instruction:")[0], re.DOTALL
        )
    ]
    assert [example["tool_call"]["name"] for example in examples] == [
        "left_click",
        "type",
        "key",
        "left_click_drag",
        "terminate",
    ]
    assert all(set(example) == {"thoughts", "action", "tool_call"} for example in examples)
    assert all("action" not in example["tool_call"]["arguments"] for example in examples)


def test_inserted_text_is_not_interpreted_as_a_template() -> None:
    """Keep Jinja-like and JSON instruction text literal in prompts and message fragments."""
    instruction = 'Type {{ literal }} and {"key": [1]} {% raw %}'
    prompt = render(
        "cuwm-qwen3vl/action_selection.j2",
        has_history=True,
        instruction=instruction,
        num_options=3,
        belief=None,
        selection_input="image",
    )
    assert f"The task instruction is:\n{instruction}\n" in prompt
    tool_call = {"name": "type", "arguments": {"text": "{{ x }} {% raw %} Don't <b>&"}}
    assert render("cuwm-qwen3vl/history_step.j2", step=4, action=tool_call) == (
        "Step 4 executed action:\n" + json.dumps(tool_call)
    )
    assert render(
        "cuwm-qwen3vl/action_option.j2",
        index=2,
        action=tool_call,
        transition=None,
        has_image=True,
    ) == (
        "Action Option 2:\n - Action:\n```json\n"
        + json.dumps(tool_call)
        + "\n```\n - Predicted State Image: see below."
    )


def test_predict_simulates_every_candidate_and_executes_the_selected_one(
    agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Generate candidates, predict both transitions, and convert only the selection."""
    text_model, image_model = world_model_backends
    responses = [
        completion(json.dumps(CANDIDATES)),
        completion('{"action_idx": 1, "thought": "Chrome must be opened first."}'),
    ]
    with patch.object(
        agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        response, actions = agent.predict("Open example.com", observation)

    assert actions == [f"pyautogui.click({int(500 * 1000 / 999)}, {int(500 * 1000 / 999)})"]
    assert len(text_model.prompts) == 2
    assert json.dumps(CANDIDATES[0]["tool_call"]) in text_model.prompts[0]
    assert "Click the Chrome icon." in text_model.prompts[0]
    assert json.dumps(CANDIDATES[1]["tool_call"]) in text_model.prompts[1]
    assert "World Model assistant for desktop applications" in text_model.prompts[0]
    assert image_model.prompts[0].startswith("Transition 1\n\n")
    with Image.open(BytesIO(text_model.screenshots[0])) as screenshot:
        assert screenshot.size == (992, 992)

    generation, selection = (call.kwargs["messages"] for call in mock_create.call_args_list)
    generation_prompt = generation[0]["content"][0]["text"]
    assert "Task instruction:\nOpen example.com" in generation_prompt
    assert "generate 2 ALTERNATIVE candidates" in generation_prompt
    assert '"name": "computer_use"' in generation_prompt
    assert '"name": "left_click"' in generation_prompt
    assert "Don't click boxes" in generation_prompt
    assert "resolution is 1000x1000" in generation_prompt
    assert count_images(generation[1]) == 1
    selection_prompt = selection[0]["content"][0]["text"]
    assert "Open example.com" in selection_prompt
    assert "between 1 and 2 (inclusive)" in selection_prompt
    assert count_images(selection[1]) == 3
    option_texts = [part["text"] for part in selection[1]["content"] if part["type"] == "text"]
    assert any("Action Option 2:" in text and "terminate" in text for text in option_texts)
    assert not any("Transition" in text for text in option_texts)

    trace = json.loads(response)
    assert [candidate["transition"] for candidate in trace["candidates"]] == [
        "Transition 1",
        "Transition 2",
    ]
    assert agent.actions == [CANDIDATES[0]["tool_call"]]
    assert len(agent.screenshots) == 1


def test_selected_scroll_path_is_supplied_to_the_world_model_and_executor(
    agent: Qwen3VLCUWMAgent,
    observation: dict,
    world_model_backends: tuple[TextModel, ImageModel],
) -> None:
    """Use the same ordered scroll action for transition prediction and execution."""
    text_model, _ = world_model_backends
    option = option_with(
        "scroll", {"coordinate": [201, 175], "pixels": -8, "pointer_path": [[302, 262]]}
    )
    responses = [
        completion(json.dumps([option, CANDIDATES[1]])),
        completion('{"action_idx": 1}'),
    ]
    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        _, actions = agent.predict("Scroll down", observation)

    assert agent.actions == [option["tool_call"]]
    assert json.dumps(option["tool_call"]) in text_model.prompts[0]
    assert actions == [
        "pyautogui.moveTo(302, 262); pyautogui.moveTo(201, 175); pyautogui.scroll(-8)"
    ]


def test_history_includes_executed_actions_within_the_window(
    agent: Qwen3VLCUWMAgent, observation: dict
) -> None:
    """Show only the most recent executed step and its screenshot to both policy requests."""
    agent.actions = [
        {"name": "type", "arguments": {"text": "first"}},
        {"name": "type", "arguments": {"text": "second"}},
    ]
    agent.screenshots = [
        base64.b64encode(encode_png((8, 8), "red")).decode(),
        base64.b64encode(encode_png((8, 8), "blue")).decode(),
    ]
    responses = [
        completion(json.dumps(CANDIDATES)),
        completion('{"action_idx": 2, "thought": "Done."}'),
    ]
    with patch.object(
        agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        _, actions = agent.predict("Open example.com", observation)

    assert actions == ["DONE"]
    generation, selection = (call.kwargs["messages"] for call in mock_create.call_args_list)
    for messages, image_count in ((generation, 2), (selection, 4)):
        texts = [part["text"] for part in messages[1]["content"] if part["type"] == "text"]
        assert 'Step 2 executed action:\n{"name": "type", "arguments": {"text": "second"}}' in texts
        assert not any("first" in text for text in texts)
        assert count_images(messages[1]) == image_count
    assert len(agent.actions) == 3

    agent.reset()
    assert agent.actions == []
    assert agent.screenshots == []


@pytest.mark.parametrize(
    "selection_response",
    [
        "not json",
        '{"action_idx": 3}',
        '{"action_idx": 0}',
        '{"action_idx": true}',
        '{"action_idx": false}',
        '{"action_idx": "1"}',
        '{"action_idx": 1.5}',
        '{"thought": "missing"}',
    ],
)
def test_invalid_selection_executes_nothing(
    agent: Qwen3VLCUWMAgent, observation: dict, selection_response: str
) -> None:
    """Return no commands and keep history unchanged when the selection is unusable."""
    responses = [completion(json.dumps(CANDIDATES)), completion(selection_response)]
    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        _, actions = agent.predict("Open example.com", observation)
    assert actions == []
    assert agent.actions == []
    assert agent.screenshots == []


@pytest.mark.parametrize("name", PROMPT_CONTEXTS)
def test_prompts_without_history_only_drop_the_history_input(name: str) -> None:
    """Describe no previous steps when K = 0 while keeping the rest of the prompt."""
    with_history = render(f"cuwm-qwen3vl/{name}.j2", has_history=True, **PROMPT_CONTEXTS[name])
    without_history = render(f"cuwm-qwen3vl/{name}.j2", has_history=False, **PROMPT_CONTEXTS[name])
    assert "previous" not in without_history.lower()
    assert without_history.endswith(with_history.splitlines()[-1])
    assert without_history.startswith(with_history.splitlines()[0])


@pytest.mark.parametrize("agent_config", [{"num_options": 2, "history_n": 0}])
def test_zero_history_omits_previous_steps(agent: Qwen3VLCUWMAgent, observation: dict) -> None:
    """Use the history-free prompts and send no previous steps when K = 0."""
    agent.actions = [{"name": "type", "arguments": {"text": "first"}}]
    agent.screenshots = [base64.b64encode(encode_png((8, 8), "red")).decode()]
    responses = [
        completion(json.dumps(CANDIDATES)),
        completion('{"action_idx": 1, "thought": "Open Chrome."}'),
    ]
    with patch.object(
        agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        _, actions = agent.predict("Open example.com", observation)

    assert len(actions) == 1
    generation, selection = (call.kwargs["messages"] for call in mock_create.call_args_list)
    for messages, image_count in ((generation, 1), (selection, 3)):
        assert "previous" not in messages[0]["content"][0]["text"].lower()
        texts = [part["text"] for part in messages[1]["content"] if part["type"] == "text"]
        assert not any("Previous steps" in text or "first" in text for text in texts)
        assert count_images(messages[1]) == image_count


def test_first_step_with_history_starts_at_the_current_screenshot(
    agent: Qwen3VLCUWMAgent, observation: dict
) -> None:
    """Send no history parts before any action is executed, as the prompt describes."""
    responses = [
        completion(json.dumps(CANDIDATES)),
        completion('{"action_idx": 1, "thought": "Open Chrome."}'),
    ]
    with patch.object(
        agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        agent.predict("Open example.com", observation)
    generation = mock_create.call_args_list[0].kwargs["messages"]
    assert "This input is empty at the first step" in generation[0]["content"][0]["text"]
    assert generation[1]["content"][0] == {
        "type": "text",
        "text": "The current screenshot is: See the image below.",
    }
    assert count_images(generation[1]) == 1


def test_unparseable_candidates_skip_simulation(
    agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Avoid world-model and selection requests when no candidate can be parsed."""
    text_model, _ = world_model_backends
    with patch.object(
        agent._client.chat.completions, "create", return_value=completion("I cannot help.")
    ) as mock_create:
        response, actions = agent.predict("Open example.com", observation)
    assert (response, actions) == ("I cannot help.", [])
    assert mock_create.call_count == 1
    assert text_model.prompts == []


def test_parse_candidates_skips_malformed_options_and_truncates(
    agent: Qwen3VLCUWMAgent, computer_use_tool: dict
) -> None:
    """Keep only valid candidates, up to the requested number."""
    options = [
        {
            "action": "Click.",
            "tool_call": {"name": "computer_use", "arguments": {"action": "wait"}},
        },
        {"action": "", "tool_call": CANDIDATES[0]["tool_call"]},
        {"action": "Fly.", "tool_call": {"name": "fly", "arguments": {}}},
        {"action": "Click.", "tool_call": {"name": "left_click", "arguments": {}}},
        {"action": "Wait.", "tool_call": {"name": "wait", "arguments": {"action": "wait"}}},
        "not an object",
        *CANDIDATES,
        option_with("wait", {}),
    ]
    response = "```json\n" + json.dumps(options) + "\n```"
    assert agent.parse_candidates(response, computer_use_tool, (1000, 1000)) == CANDIDATES


def test_parse_candidates_keeps_the_first_of_identical_tool_calls(
    agent: Qwen3VLCUWMAgent, computer_use_tool: dict
) -> None:
    """Drop repeated tool calls before truncation, regardless of their descriptions."""
    duplicate = {
        "thoughts": "Another reason.",
        "action": "Open the browser.",
        "tool_call": {"name": "left_click", "arguments": {"coordinate": [500.0, 500]}},
    }
    options = [CANDIDATES[0], duplicate, CANDIDATES[0], *CANDIDATES[1:]]
    assert agent.parse_candidates(json.dumps(options), computer_use_tool, (1000, 1000)) == (
        CANDIDATES
    )


def test_duplicate_candidates_are_simulated_once(
    agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Run CUWM once per distinct tool call and number the remaining options consecutively."""
    text_model, image_model = world_model_backends
    responses = [
        completion(json.dumps([CANDIDATES[0], CANDIDATES[0], CANDIDATES[1]])),
        completion('{"action_idx": 2, "thought": "Done."}'),
    ]
    with patch.object(
        agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        _, actions = agent.predict("Open example.com", observation)
    assert actions == ["DONE"]
    assert len(text_model.prompts) == len(image_model.prompts) == 2
    selection = mock_create.call_args_list[1].kwargs["messages"]
    assert "between 1 and 2 (inclusive)" in selection[0]["content"][0]["text"]


def test_single_candidate_is_executed_without_simulation_or_selection(
    agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Skip CUWM and the selection request when only one candidate remains."""
    text_model, image_model = world_model_backends
    with patch.object(
        agent._client.chat.completions,
        "create",
        return_value=completion(json.dumps([CANDIDATES[0], CANDIDATES[0]])),
    ) as mock_create:
        response, actions = agent.predict("Open example.com", observation)
    assert mock_create.call_count == 1
    assert text_model.prompts == image_model.prompts == []
    assert actions == [f"pyautogui.click({int(500 * 1000 / 999)}, {int(500 * 1000 / 999)})"]
    assert json.loads(response) == {
        "candidates": [CANDIDATES[0] | {"transition": None}],
        "selection": None,
    }
    assert agent.actions == [CANDIDATES[0]["tool_call"]]


@pytest.mark.parametrize("agent_config", [{"num_options": 3, "history_n": 1}])
def test_truncated_simulation_drops_only_that_candidate(
    agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Keep the task running and number the remaining options consecutively."""
    text_model, image_model = world_model_backends
    text_model.truncated_calls = {1}
    responses = [
        completion(json.dumps([*CANDIDATES, option_with("wait", {})])),
        completion('{"action_idx": 1}'),
    ]
    with patch.object(
        agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        response, actions = agent.predict("Open example.com", observation)
    assert len(text_model.prompts) == 3
    assert len(image_model.prompts) == 2
    selection = mock_create.call_args_list[1].kwargs["messages"]
    assert "between 1 and 2 (inclusive)" in selection[0]["content"][0]["text"]
    assert [candidate["tool_call"]["name"] for candidate in json.loads(response)["candidates"]] == [
        "terminate",
        "wait",
    ]
    assert actions == ["DONE"]


def test_one_untruncated_simulation_is_executed_without_selection(
    agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Execute the only candidate left after dropping a truncated simulation."""
    text_model, _ = world_model_backends
    text_model.truncated_calls = {2}
    with patch.object(
        agent._client.chat.completions,
        "create",
        return_value=completion(json.dumps(CANDIDATES)),
    ) as mock_create:
        response, actions = agent.predict("Open example.com", observation)
    assert mock_create.call_count == 1
    assert json.loads(response)["candidates"] == [CANDIDATES[0] | {"transition": "Transition 1"}]
    assert len(actions) == 1


def test_every_truncated_simulation_executes_nothing(
    agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Return no commands and keep history unchanged when no simulation completes."""
    text_model, _ = world_model_backends
    text_model.truncated_calls = {1, 2}
    with patch.object(
        agent._client.chat.completions,
        "create",
        return_value=completion(json.dumps(CANDIDATES)),
    ) as mock_create:
        response, actions = agent.predict("Open example.com", observation)
    assert mock_create.call_count == 1
    assert json.loads(response) == {"candidates": [], "selection": None}
    assert actions == []
    assert agent.actions == agent.screenshots == []


@pytest.mark.parametrize(
    "agent_config, text_calls, image_calls, selection_images, has_text, has_image",
    [
        ({"num_options": 2, "history_n": 1}, 2, 2, 3, False, True),
        ({"num_options": 2, "history_n": 1, "selection_input": "text"}, 2, 0, 1, True, False),
        (
            {"num_options": 2, "history_n": 1, "selection_input": "image_text"},
            2,
            2,
            3,
            True,
            True,
        ),
        ({"num_options": 2, "history_n": 1, "selection_input": "actions"}, 0, 0, 1, False, False),
    ],
)
def test_selection_input_selects_the_predictions_shown_to_the_selector(
    agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
    text_calls: int,
    image_calls: int,
    selection_images: int,
    has_text: bool,
    has_image: bool,
) -> None:
    """Run only the world-model stages whose predictions the selector receives."""
    text_model, image_model = world_model_backends
    responses = [completion(json.dumps(CANDIDATES)), completion('{"action_idx": 2}')]
    with patch.object(
        agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        response, actions = agent.predict("Open example.com", observation)
    assert actions == ["DONE"]
    assert (len(text_model.prompts), len(image_model.prompts)) == (text_calls, image_calls)
    selection = mock_create.call_args_list[1].kwargs["messages"]
    system_prompt = selection[0]["content"][0]["text"]
    assert ("predicted_state_description" in system_prompt) is has_text
    assert ("predicted_state_image" in system_prompt) is has_image
    assert ("diffusion artifacts" in system_prompt) is has_image
    assert count_images(selection[1]) == selection_images
    option_texts = [
        part["text"] for part in selection[1]["content"] if "Action Option" in part.get("text", "")
    ]
    assert len(option_texts) == 2
    assert all(
        ("Predicted State Description:\nTransition" in text) is has_text for text in option_texts
    )
    assert all(("Predicted State Image" in text) is has_image for text in option_texts)
    transitions = [candidate["transition"] for candidate in json.loads(response)["candidates"]]
    assert transitions == (["Transition 1", "Transition 2"] if text_calls else [None, None])


@pytest.mark.parametrize("agent_config", [{"num_options": 2, "selection_input": "none"}])
def test_no_selection_input_executes_the_first_candidate(
    agent: Qwen3VLCUWMAgent, observation: dict
) -> None:
    """Execute the proposer's first candidate without a world model or selection request."""
    with patch.object(
        agent._client.chat.completions,
        "create",
        return_value=completion(json.dumps(CANDIDATES[::-1])),
    ) as mock_create:
        response, actions = agent.predict("Open example.com", observation)
    assert mock_create.call_count == 1
    assert actions == ["DONE"]
    assert json.loads(response)["selection"] is None


def test_unknown_selection_input_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail at construction for a selection input the agent cannot provide."""
    with pytest.raises(ValueError, match="selection_input"):
        Qwen3VLCUWMAgent({"selection_input": "video"})


def test_literal_newline_in_typed_text_presses_enter(
    agent: Qwen3VLCUWMAgent, computer_use_tool: dict, observation: dict
) -> None:
    """Decode a twice-escaped newline so the executor presses Enter instead of typing it."""
    option = option_with("type", {"text": "chrome://extensions/\\n"})
    assert json.dumps(option).count("\\\\n") == 1
    [candidate] = agent.parse_candidates(json.dumps([option]), computer_use_tool, (1000, 1000))
    assert candidate["tool_call"]["arguments"] == {"text": "chrome://extensions/\n"}
    with patch.object(
        agent._client.chat.completions, "create", return_value=completion(json.dumps([option]))
    ):
        _, actions = agent.predict("Open the extensions page", observation)
    assert actions == [
        "pyautogui.typewrite('chrome://extensions/', interval=0.03)",
        "pyautogui.press('enter')",
    ]


def option_with(name: object, arguments: object) -> dict:
    """Wrap a tool call in a described option."""
    return {"action": "Act.", "tool_call": {"name": name, "arguments": arguments}}


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("key", {"keys": ["ctrl", "s"]}),
        ("type", {"text": "hello\n"}),
        ("mouse_move", {"coordinate": [0, 0]}),
        ("left_click", {"coordinate": [999, 999.5]}),
        ("left_click_drag", {"coordinate": [10, 20]}),
        ("right_click", {"coordinate": [1, 2]}),
        ("middle_click", {"coordinate": [1, 2]}),
        ("double_click", {"coordinate": [1, 2]}),
        ("scroll", {"pixels": -5}),
        ("scroll", {"pixels": -5, "coordinate": [1, 2]}),
        ("scroll", {"pixels": -5, "coordinate": [1, 2], "pointer_path": [[3, 4]]}),
        ("wait", {}),
        ("wait", {"time": 2.5}),
        ("terminate", {"status": "failure"}),
    ],
)
def test_valid_arguments_for_every_action(
    name: str, arguments: dict, computer_use_tool: dict
) -> None:
    """Accept each action with the arguments its PyAutoGUI conversion uses."""
    schema = build_option_schema(computer_use_tool, (1000, 1000))
    assert Draft202012Validator(schema).is_valid(option_with(name, arguments))


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("computer_use", {"action": "wait"}),
        ("fly", {}),
        (["left_click"], {"coordinate": [1, 2]}),
        ("left_click", {}),
        ("left_click", {"coordinate": [1, 2], "action": "left_click"}),
        ("left_click", {"coordinate": [1, 2], "button": "left"}),
        ("left_click", {"coordinate": [1]}),
        ("left_click", {"coordinate": [1000, 2]}),
        ("left_click", {"coordinate": [-1, 2]}),
        ("left_click", {"coordinate": ["1", 2]}),
        ("left_click", {"coordinate": [True, 2]}),
        ("left_click", {"coordinate": "1, 2"}),
        ("left_click", [1, 2]),
        ("left_click_drag", {"coordinate": [1, 2], "duration": 1}),
        ("key", {}),
        ("key", {"keys": []}),
        ("key", {"keys": ["ctrl", " "]}),
        ("key", {"keys": "ctrl+s"}),
        ("type", {}),
        ("type", {"text": ""}),
        ("scroll", {}),
        ("scroll", {"pixels": "5"}),
        ("scroll", {"pixels": True}),
        ("scroll", {"pixels": 2, "pointer_path": [[3, 4]]}),
        ("scroll", {"pixels": 2, "coordinate": [1, 2], "pointer_path": [[1000, 4]]}),
        ("scroll", {"pixels": 2, "coordinate": [1, 2], "pointer_path": [[3]]}),
        ("left_click", {"coordinate": [1, 2], "pointer_path": [[3, 4]]}),
        ("wait", {"time": -1}),
        ("terminate", {}),
        ("terminate", {"status": "done"}),
    ],
)
def test_invalid_arguments_are_rejected(
    name: object, arguments: object, computer_use_tool: dict
) -> None:
    """Reject tool calls that the tool definition or the PyAutoGUI conversion cannot use."""
    schema = build_option_schema(computer_use_tool, (1000, 1000))
    assert not Draft202012Validator(schema).is_valid(option_with(name, arguments))


@pytest.mark.parametrize(
    "option",
    [
        {"tool_call": {"name": "wait", "arguments": {}}},
        {"action": " ", "tool_call": {"name": "wait", "arguments": {}}},
        {"action": "Wait.", "tool_call": {"arguments": {}}},
        {"action": "Wait.", "tool_call": {"name": "wait"}},
        {"action": "Wait.", "thoughts": 1, "tool_call": CANDIDATES[0]["tool_call"]},
        "not an object",
    ],
)
def test_malformed_options_are_rejected(option: object, computer_use_tool: dict) -> None:
    """Require a described tool call with a name, arguments, and string thoughts."""
    schema = build_option_schema(computer_use_tool, (1000, 1000))
    assert not Draft202012Validator(schema).is_valid(option)


def test_whole_number_selection_selects_that_option(agent: Qwen3VLCUWMAgent) -> None:
    """Accept JSON whole numbers such as 2.0 as integer indices."""
    assert agent.parse_selection('{"action_idx": 2.0}', 2) == 1


def test_absolute_coordinates_are_bounded_by_the_processed_screenshot(
    agent: Qwen3VLCUWMAgent, observation: dict
) -> None:
    """Bound absolute coordinates by the processed screenshot shown to the policy."""
    agent.coordinate_type = "absolute"
    candidates = [
        {
            "action": f"Click at {x}.",
            "tool_call": {"name": "left_click", "arguments": {"coordinate": [x, 10]}},
        }
        for x in (991, 992)
    ]
    responses = [
        completion(json.dumps(candidates)),
        completion('{"action_idx": 1, "thought": "Only valid option."}'),
    ]
    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        response, actions = agent.predict("Click near the edge", observation)
    assert [candidate["action"] for candidate in json.loads(response)["candidates"]] == [
        "Click at 991."
    ]
    assert actions == [f"pyautogui.click({int(991 * 1000 / 992)}, {int(10 * 1000 / 992)})"]


INITIAL_OPERATIONS = {
    "operations": [
        {
            "op": "upsert",
            "entity": "desktop",
            "attribute": "active_application",
            "value": "Google Chrome",
            "certainty": "certain",
            "evidence": {"source": "observation", "description": "Chrome window is visible"},
        }
    ]
}
VERIFICATION = {
    "outcome": "confirmed",
    "confirmed_changes": ["Chrome opened"],
    "contradicted_changes": [],
    "unobservable_changes": [],
    "unexpected_changes": [],
}


class BeliefTextModel:
    """Multimodal text substitute for the belief tracker returning queued responses."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.requests: list[tuple[list[bytes], str]] = []

    def generate_from_images(
        self, screenshots: list[bytes], prompt: str, *, system_prompt: str
    ) -> str:
        """Record the screenshots and prompt and return the next queued response."""
        self.requests.append((screenshots, prompt))
        return self.responses.pop(0)


@pytest.fixture
def belief_targets() -> list[str]:
    """Condition both the policy and the world model on the belief."""
    return ["policy", "world_model"]


@pytest.fixture
def belief_text_model() -> BeliefTextModel:
    """Answer the initialization, verification, and update requests of two steps."""
    return BeliefTextModel(
        [json.dumps(INITIAL_OPERATIONS), json.dumps(VERIFICATION), '{"operations": []}']
    )


@pytest.fixture
def belief_agent(
    monkeypatch: pytest.MonkeyPatch,
    world_model_backends: tuple[TextModel, ImageModel],
    belief_text_model: BeliefTextModel,
    belief_targets: list[str],
) -> Qwen3VLCUWMAgent:
    """Build an EVU belief agent with recording world-model and belief backends."""
    text_model, image_model = world_model_backends
    loaded_belief_paths: list[str] = []

    def load_belief_settings(path: str) -> dict:
        """Record the belief configuration path."""
        loaded_belief_paths.append(path)
        return {"mode": "evu", "model": "qwen3-vl"}

    monkeypatch.setenv("OPENAI_BASE_URL", "https://text.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "text-key")
    monkeypatch.setattr(qwen3vl_cuwm, "load_cuwm_config", lambda path: {})
    monkeypatch.setattr(
        qwen3vl_cuwm,
        "build_cuwm",
        lambda settings: CUWM(text_model, image_model, prompt_set=settings["prompt_set"]),
    )
    monkeypatch.setattr(qwen3vl_cuwm, "load_belief_config", load_belief_settings)
    monkeypatch.setattr(
        qwen3vl_cuwm,
        "build_belief_tracker",
        lambda settings: BeliefTracker(belief_text_model, settings["mode"]),
    )
    built_agent = Qwen3VLCUWMAgent(
        {
            "num_options": 2,
            "history_n": 1,
            "belief_config": "config/belief.toml",
            "belief_targets": belief_targets,
        }
    )
    assert loaded_belief_paths == ["config/belief.toml"]
    return built_agent


def policy_prompts(mock_create: MagicMock) -> list[str]:
    """Return the system prompts of every recorded policy request."""
    return [call.kwargs["messages"][0]["content"][0]["text"] for call in mock_create.call_args_list]


def run_step(agent: Qwen3VLCUWMAgent, observation: dict, selection: int) -> MagicMock:
    """Run one predict step selecting the given one-based candidate, returning the mock."""
    responses = [
        completion(json.dumps(CANDIDATES)),
        completion(json.dumps({"action_idx": selection})),
    ]
    with patch.object(
        agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        agent.predict("Open example.com", observation)
    return mock_create


def test_agent_without_belief_configuration_tracks_no_belief(
    agent: Qwen3VLCUWMAgent, observation: dict
) -> None:
    """Keep the existing agent behavior when no belief configuration is given."""
    responses = [completion(json.dumps(CANDIDATES)), completion('{"action_idx": 1}')]
    with patch.object(agent._client.chat.completions, "create", side_effect=responses):
        response, _ = agent.predict("Open example.com", observation)
    assert set(json.loads(response)) == {"candidates", "selection"}
    assert agent.belief is None
    assert agent.pending_transition is None


def test_belief_is_initialized_and_conditions_policy_and_world_model(
    belief_agent: Qwen3VLCUWMAgent,
    belief_text_model: BeliefTextModel,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Initialize from the first screenshot and pass the same belief to every component."""
    text_model, _ = world_model_backends
    responses = [completion(json.dumps(CANDIDATES)), completion('{"action_idx": 1}')]
    with patch.object(
        belief_agent._client.chat.completions, "create", side_effect=responses
    ) as mock_create:
        response, _ = belief_agent.predict("Open example.com", observation)

    [(screenshots, prompt)] = belief_text_model.requests
    assert screenshots == [text_model.screenshots[0]]
    assert "Task instruction:\nOpen example.com" in prompt
    assert belief_agent.belief is not None
    assert belief_agent._belief_tracker is not None
    rendered = belief_agent._belief_tracker.render_belief(belief_agent.belief)
    assert '"Google Chrome"' in rendered
    assert all("Belief about the environment state" in text for text in policy_prompts(mock_create))
    assert all(rendered in text for text in policy_prompts(mock_create))
    assert len(text_model.prompts) == 2
    assert all(f"Belief About Environment State:\n{rendered}\n" in p for p in text_model.prompts)
    trace = json.loads(response)
    assert trace["belief"]["claims"][0]["value"] == "Google Chrome"
    assert trace["belief_update"] == {"initialize_response": json.dumps(INITIAL_OPERATIONS)}


def test_executed_action_and_its_prediction_update_the_belief_at_the_next_step(
    belief_agent: Qwen3VLCUWMAgent,
    belief_text_model: BeliefTextModel,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
) -> None:
    """Verify the selected candidate's prediction against the next screenshot, then update."""
    text_model, _ = world_model_backends
    run_step(belief_agent, observation, selection=2)
    pending = belief_agent.pending_transition
    assert pending is not None
    assert pending.step == 1
    assert pending.tool_call == CANDIDATES[1]["tool_call"]
    assert pending.action == CANDIDATES[1]["action"]
    assert pending.predicted_transition == "Transition 2"
    assert pending.screenshot == text_model.screenshots[0]

    next_observation = {"screenshot": encode_png((1000, 1000), "black")}
    run_step(belief_agent, next_observation, selection=1)
    (_, _), (verify_images, verify_prompt), (update_images, update_prompt) = (
        belief_text_model.requests
    )
    assert verify_images == update_images == [text_model.screenshots[0], text_model.screenshots[2]]
    assert "Transition 2" in verify_prompt
    assert '"name": "terminate"' in verify_prompt
    assert json.dumps(VERIFICATION) in update_prompt
    assert belief_agent.belief is not None
    assert belief_agent.belief.step == 1
    assert belief_agent.pending_transition is not None
    assert belief_agent.pending_transition.step == 2


def test_candidates_are_simulated_without_changing_the_belief(
    belief_agent: Qwen3VLCUWMAgent,
    belief_text_model: BeliefTextModel,
    observation: dict,
) -> None:
    """Make no belief requests between initialization and the next real observation."""
    run_step(belief_agent, observation, selection=1)
    belief = belief_agent.belief
    assert len(belief_text_model.requests) == 1
    assert belief_agent.belief is belief


@pytest.mark.parametrize(
    "belief_targets, has_policy_belief, has_world_model_belief",
    [(["world_model"], False, True), (["policy"], True, False), ([], False, False)],
)
def test_belief_targets_select_the_conditioned_components(
    belief_agent: Qwen3VLCUWMAgent,
    world_model_backends: tuple[TextModel, ImageModel],
    observation: dict,
    has_policy_belief: bool,
    has_world_model_belief: bool,
) -> None:
    """Condition only the configured components, as in the factorial belief ablation."""
    text_model, _ = world_model_backends
    mock_create = run_step(belief_agent, observation, selection=1)
    assert all(
        ("Belief about the environment state" in text) is has_policy_belief
        for text in policy_prompts(mock_create)
    )
    assert all(
        ("Belief About Environment State" in prompt) is has_world_model_belief
        for prompt in text_model.prompts
    )
    assert belief_agent.belief is not None


@pytest.mark.parametrize("selection_response", ["not json", '{"action_idx": 3}'])
def test_unexecuted_step_leaves_no_transition_to_update_from(
    belief_agent: Qwen3VLCUWMAgent,
    belief_text_model: BeliefTextModel,
    observation: dict,
    selection_response: str,
) -> None:
    """Keep the belief when no action was executed, so no update follows."""
    responses = [completion(json.dumps(CANDIDATES)), completion(selection_response)]
    with patch.object(belief_agent._client.chat.completions, "create", side_effect=responses):
        _, actions = belief_agent.predict("Open example.com", observation)
    assert actions == []
    assert belief_agent.pending_transition is None
    belief = belief_agent.belief
    run_step(belief_agent, observation, selection=1)
    assert len(belief_text_model.requests) == 1
    assert belief_agent.belief is belief


def test_unparseable_candidates_still_report_the_belief(
    belief_agent: Qwen3VLCUWMAgent, observation: dict
) -> None:
    """Record the belief update with the raw generation when no candidate is valid."""
    with patch.object(
        belief_agent._client.chat.completions, "create", return_value=completion("No idea.")
    ):
        response, actions = belief_agent.predict("Open example.com", observation)
    assert actions == []
    trace = json.loads(response)
    assert trace["generation"] == "No idea."
    assert trace["belief"]["claims"][0]["value"] == "Google Chrome"


def test_reset_clears_the_belief_and_pending_transition(
    belief_agent: Qwen3VLCUWMAgent,
    belief_text_model: BeliefTextModel,
    observation: dict,
) -> None:
    """Start every task from a new belief, initialized from its first screenshot."""
    run_step(belief_agent, observation, selection=1)
    belief_agent.reset()
    assert belief_agent.belief is None
    assert belief_agent.pending_transition is None
    belief_text_model.responses = [json.dumps(INITIAL_OPERATIONS)]
    run_step(belief_agent, observation, selection=1)
    assert "Task instruction:" in belief_text_model.requests[-1][1]
    assert len(belief_text_model.requests[-1][0]) == 1


def test_unknown_belief_targets_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail at construction for a component that cannot be conditioned on the belief."""
    monkeypatch.setattr(qwen3vl_cuwm, "load_cuwm_config", lambda path: {})
    monkeypatch.setattr(qwen3vl_cuwm, "build_cuwm", lambda settings: None)
    with pytest.raises(ValueError, match="belief_targets"):
        Qwen3VLCUWMAgent({"belief_targets": ["selection"]})


@pytest.mark.parametrize(
    "name, text_model_name, image_lora_path",
    [
        ("agent-qwen3vl-belief.toml", "qwen3-vl", None),
        ("agent-qwen3vl-belief-lora.toml", "qwen3-vl-cuwm", "PLACEHOLDER/flux2-klein-4b-cuwm-lora"),
    ],
)
def test_committed_belief_agent_configurations_build(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    text_model_name: str,
    image_lora_path: str | None,
) -> None:
    """Compose the raw and LoRA belief agents from the shipped configuration files."""
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo_root)
    for variable in ("OPENAI_BASE_URL", "IMAGE_BASE_URL"):
        monkeypatch.setenv(variable, "https://inference.test/v1")
    for variable in ("OPENAI_API_KEY", "IMAGE_API_KEY"):
        monkeypatch.setenv(variable, "test-key")
    with (repo_root / "config" / name).open("rb") as config_file:
        built_agent = Qwen3VLCUWMAgent(tomllib.load(config_file))
    assert built_agent.belief_targets == ("policy", "world_model")
    assert built_agent._belief_tracker is not None
    assert built_agent._belief_tracker.mode == "evu"
    world_model = built_agent._world_model
    assert world_model is not None
    text_model = world_model._text_model
    image_model = world_model._image_model
    assert isinstance(text_model, OpenAITextModel)
    assert isinstance(image_model, VLLMOmniImageModel)
    assert text_model.model == text_model_name
    assert image_model.lora_path == image_lora_path


def read_belief_spans(experiment: ExperimentLog) -> list[dict]:
    """Read the `belief` spans that a task recorded.

    Args:
        experiment: Experiment holding one task, `task-1`.

    Returns:
        Belief span records in completion order.
    """
    lines = (experiment.root / "tasks/task-1/spans.jsonl").read_text(encoding="utf-8")
    records = [json.loads(line) for line in lines.splitlines()]
    return [record for record in records if record["name"] == "belief"]


def test_belief_runs_record_the_belief_of_every_step(
    belief_agent: Qwen3VLCUWMAgent, observation: dict, tmp_path: Path
) -> None:
    """Record b_t with the tracker mode as a span output at every step of a belief run."""
    experiment = ExperimentLog(tmp_path / "experiment")
    with experiment.start_task("chrome", "task-1"):
        run_step(belief_agent, observation, selection=2)
        run_step(belief_agent, {"screenshot": encode_png((1000, 1000), "black")}, selection=1)
    first, second = read_belief_spans(experiment)
    assert (first["inputs"], second["inputs"]) == ({"step": 0}, {"step": 1})
    assert first["outputs"]["mode"] == second["outputs"]["mode"] == "evu"
    assert first["outputs"]["step"] == 0
    assert first["outputs"]["claims"][0]["value"] == "Google Chrome"
    assert second["outputs"]["step"] == 1
    assert second["outputs"]["claims"] == first["outputs"]["claims"]
    assert second["outputs"]["text"] == ""


def test_runs_without_belief_record_no_belief(
    agent: Qwen3VLCUWMAgent, observation: dict, tmp_path: Path
) -> None:
    """Record nothing extra when the agent tracks no belief."""
    experiment = ExperimentLog(tmp_path / "experiment")
    with experiment.start_task("chrome", "task-1"):
        run_step(agent, observation, selection=1)
    assert read_belief_spans(experiment) == []


@pytest.mark.parametrize(
    "name, belief_mode",
    [
        ("agent-qwen3vl-cuwm-text.toml", None),
        ("agent-qwen3vl-belief-structured-text.toml", "structured"),
        ("agent-qwen3vl-belief-evu-text.toml", "evu"),
    ],
)
def test_committed_text_grid_configurations_build(
    monkeypatch: pytest.MonkeyPatch, name: str, belief_mode: str | None
) -> None:
    """Compose the text-only grid agents with the expected belief tracker mode."""
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo_root)
    for variable in ("OPENAI_BASE_URL", "IMAGE_BASE_URL"):
        monkeypatch.setenv(variable, "https://inference.test/v1")
    for variable in ("OPENAI_API_KEY", "IMAGE_API_KEY"):
        monkeypatch.setenv(variable, "test-key")
    with (repo_root / "config" / name).open("rb") as config_file:
        built_agent = Qwen3VLCUWMAgent(tomllib.load(config_file))
    assert built_agent.selection_input == "text"
    assert built_agent.num_options == 5
    if belief_mode is None:
        assert built_agent._belief_tracker is None
    else:
        assert built_agent.belief_targets == ("policy", "world_model")
        assert built_agent._belief_tracker is not None
        assert built_agent._belief_tracker.mode == belief_mode


@pytest.mark.parametrize(
    "name, selection_input, belief_mode",
    [
        ("agent-qwen3vl-cuwm-image-t3.toml", "image", None),
        ("agent-qwen3vl-belief-evu-image-t3.toml", "image", "evu"),
        ("agent-qwen3vl-belief-structured-image-t3.toml", "image", "structured"),
        ("agent-qwen3vl-cuwm-image-text-t3.toml", "image_text", None),
        ("agent-qwen3vl-belief-evu-image-text-t3.toml", "image_text", "evu"),
        ("agent-qwen3vl-belief-structured-image-text-t3.toml", "image_text", "structured"),
    ],
)
def test_committed_image_grid_configurations_build(
    monkeypatch: pytest.MonkeyPatch, name: str, selection_input: str, belief_mode: str | None
) -> None:
    """Compose the image grid agents with the base text model and the T3 image adapter."""
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo_root)
    for variable in ("OPENAI_BASE_URL", "IMAGE_BASE_URL"):
        monkeypatch.setenv(variable, "https://inference.test/v1")
    for variable in ("OPENAI_API_KEY", "IMAGE_API_KEY"):
        monkeypatch.setenv(variable, "test-key")
    with (repo_root / "config" / name).open("rb") as config_file:
        built_agent = Qwen3VLCUWMAgent(tomllib.load(config_file))
    assert built_agent.selection_input == selection_input
    assert built_agent.num_options == 5
    world_model = built_agent._world_model
    assert isinstance(world_model, CUWM)
    assert isinstance(world_model._text_model, OpenAITextModel)
    assert world_model._text_model.model == "qwen3-vl"
    assert isinstance(world_model._image_model, VLLMOmniImageModel)
    _, fields = world_model._image_model.build_edit_request("Edit")
    assert json.loads(str(fields["lora"]))["path"] == (
        "/root/.cache/huggingface/adapters/t3-visual-cuwm-r16"
    )
    if belief_mode is None:
        assert built_agent._belief_tracker is None
    else:
        assert built_agent.belief_targets == ("policy", "world_model")
        assert built_agent._belief_tracker is not None
        assert built_agent._belief_tracker.mode == belief_mode
