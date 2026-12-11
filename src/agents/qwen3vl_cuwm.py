import base64
import json
import logging
import re
from dataclasses import asdict

import jsonschema
import openai
from decouple import config

from agents.base import Agent
from agents.qwen3vl_common import (
    build_computer_use_tool,
    build_image_content,
    convert_tool_call_to_pyautogui,
    prepare_screenshot,
    process_image,
    request_chat_completion,
)
from belief.config import build_belief_tracker, load_belief_config
from belief.state import BeliefState
from belief.tracker import ExecutedTransition
from experiment_log import SpanType, span
from prompts import render
from world_models.backends.openai_text import TruncatedResponseError
from world_models.config import build_cuwm, load_cuwm_config
from world_models.cuwm import CUWM

logger = logging.getLogger(__name__)

PROMPT_SET = "cuwm-qwen3vl"
RELATIVE_COORDINATE_SPACE = (1000, 1000)
BELIEF_TARGETS = ("policy", "world_model")
SIMULATED_SELECTION_INPUTS = ("image", "text", "image_text")
SELECTION_INPUTS = (*SIMULATED_SELECTION_INPUTS, "actions", "none")
REQUIRED_ARGUMENTS = {
    "key": ["keys"],
    "type": ["text"],
    "mouse_move": ["coordinate"],
    "left_click": ["coordinate"],
    "left_click_drag": ["coordinate"],
    "right_click": ["coordinate"],
    "middle_click": ["coordinate"],
    "double_click": ["coordinate"],
    "scroll": ["pixels"],
    "terminate": ["status"],
}


def build_option_schema(computer_use_tool: dict, coordinate_space: tuple[int, int]) -> dict:
    """Build the JSON schema of one action option proposed by the policy.

    The tool call `name` is one of the actions enumerated by the tool definition shown to the
    policy, and the argument names, types, and enumerations come from its other parameters. The
    schema adds the arguments each action's PyAutoGUI conversion uses, nonempty keys and text, a
    nonnegative wait time, and coordinates inside the coordinate space.

    Args:
        computer_use_tool: Tool definition shown to the policy.
        coordinate_space: Width and height of the coordinate frame stated to the policy.

    Returns:
        JSON schema (draft 2020-12) of an option with `thoughts`, `action`, and `tool_call`.
    """
    parameters = computer_use_tool["function"]["parameters"]["properties"]
    coordinate_constraints = {
        "prefixItems": [
            {"type": "number", "minimum": 0, "exclusiveMaximum": bound}
            for bound in coordinate_space
        ],
        "minItems": 2,
        "items": False,
    }
    argument_constraints = {
        "keys": {"minItems": 1, "items": {"type": "string", "pattern": r"\S"}},
        "text": {"minLength": 1},
        "coordinate": coordinate_constraints,
        "pointer_path": {
            "items": {"type": "array"} | coordinate_constraints,
            "minItems": 1,
        },
        "time": {"minimum": 0},
    }
    arguments_schema = {
        "type": "object",
        "properties": {name: schema for name, schema in parameters.items() if name != "action"},
        "additionalProperties": False,
    }
    action_requirements: list[dict] = [
        {
            "if": {"properties": {"name": {"const": action}}},
            "then": {"properties": {"arguments": {"required": required}}},
        }
        for action, required in REQUIRED_ARGUMENTS.items()
    ]
    action_requirements.append(
        {
            "if": {"properties": {"name": {"const": "scroll"}}},
            "then": {
                "properties": {"arguments": {"dependentRequired": {"pointer_path": ["coordinate"]}}}
            },
            "else": {"properties": {"arguments": {"properties": {"pointer_path": False}}}},
        }
    )
    return {
        "type": "object",
        "required": ["action", "tool_call"],
        "properties": {
            "thoughts": {"type": "string"},
            "action": {"type": "string", "pattern": r"\S"},
            "tool_call": {
                "type": "object",
                "required": ["name", "arguments"],
                "properties": {
                    "name": {"enum": parameters["action"]["enum"]},
                    "arguments": {
                        "allOf": [arguments_schema, {"properties": argument_constraints}]
                    },
                },
                "allOf": action_requirements,
            },
        },
    }


class Qwen3VLCUWMAgent(Agent):
    """Qwen3-VL agent that simulates candidate actions with CUWM before executing one.

    Each step generates candidate tool calls, predicts each candidate's next
    screenshot with CUWM, and executes the candidate whose predicted outcome the policy selects.
    The selection input can instead be the predicted transition text, both predictions, the
    candidate actions alone, or nothing, which executes the first candidate.
    With a belief configuration, the agent also tracks an active belief about the partially
    observable environment state, updated only from executed actions and real observations, and
    conditions the policy, the textual world model, or both on it.

    Attributes:
        model: Served Qwen3-VL identifier used for candidate generation and selection.
        max_tokens: Maximum number of tokens generated per policy request.
        top_p: Nucleus sampling probability mass for policy requests.
        temperature: Sampling temperature for policy requests.
        history_n: Number of previous screenshot and action pairs shown to the policy; zero
            renders the prompts without a history input.
        coordinate_type: Either absolute processed-image pixels or relative 1000x1000 coordinates.
        num_options: Number of candidate actions requested per step.
        cuwm_config: Path to the CUWM TOML configuration; its prompt_set is replaced by the
            `cuwm-qwen3vl` templates, which do not require an application name.
        selection_input: Prediction shown to the selector for every candidate: `image`, `text`,
            or `image_text`; `actions` selects from the candidate actions without the world
            model, and `none` executes the first candidate without a selection request.
        belief_config: Path to the belief tracker TOML configuration, or None to act without a
            belief.
        belief_targets: Components conditioned on the belief, a subset of `policy` and
            `world_model`; an empty list tracks the belief without using it.
        actions: Executed tool calls with an action `name` and its `arguments`, one per
            completed step.
        screenshots: Base64 processed screenshots on which each executed action was taken.
        belief: Current belief, or None before the first step or without belief tracking.
        pending_transition: Last executed action awaiting the observation that updates the
            belief, or None.

    Args:
        agent_config: Agent configuration whose keys override the keyword defaults.
        model: Default served Qwen3-VL identifier.
        max_tokens: Default maximum number of generated tokens.
        top_p: Default nucleus sampling probability mass.
        temperature: Default sampling temperature.
        history_n: Default number of previous steps shown to the policy.
        coordinate_type: Default coordinate convention.
        num_options: Default number of candidate actions.
        cuwm_config: Default path to the CUWM TOML configuration.
        selection_input: Default prediction shown to the selector.
        belief_config: Default path to the belief TOML configuration.
        belief_targets: Default components conditioned on the belief.
    """

    action_space: str = "pyautogui"
    observation_type: str = "screenshot"

    def __init__(
        self,
        agent_config: dict | None = None,
        *,
        model: str = "qwen3-vl",
        max_tokens: int = 32768,
        top_p: float = 0.9,
        temperature: float = 0.0,
        history_n: int = 4,
        coordinate_type: str = "relative",
        num_options: int = 5,
        cuwm_config: str = "config/cuwm.toml",
        selection_input: str = "image",
        belief_config: str | None = None,
        belief_targets: tuple[str, ...] = BELIEF_TARGETS,
    ) -> None:
        super().__init__(agent_config or {})
        cfg = self.config
        self.model = cfg.get("model", model)
        self.max_tokens = cfg.get("max_tokens", max_tokens)
        self.top_p = cfg.get("top_p", top_p)
        self.temperature = cfg.get("temperature", temperature)
        self.history_n = cfg.get("history_n", history_n)
        self.coordinate_type = cfg.get("coordinate_type", coordinate_type)
        self.num_options = cfg.get("num_options", num_options)
        self.cuwm_config = cfg.get("cuwm_config", cuwm_config)
        self.selection_input = cfg.get("selection_input", selection_input)
        if self.selection_input not in SELECTION_INPUTS:
            raise ValueError(f"selection_input must be one of {SELECTION_INPUTS}.")
        self.belief_config = cfg.get("belief_config", belief_config)
        self.belief_targets = tuple(cfg.get("belief_targets", belief_targets))
        if not set(self.belief_targets) <= set(BELIEF_TARGETS):
            raise ValueError(f"belief_targets must be a subset of {BELIEF_TARGETS}.")
        self.actions: list[dict] = []
        self.screenshots: list[str] = []
        self.belief: BeliefState | None = None
        self.pending_transition: ExecutedTransition | None = None

        self._client = openai.OpenAI(
            base_url=config("OPENAI_BASE_URL"), api_key=config("OPENAI_API_KEY")
        )
        self._world_model = (
            build_cuwm(load_cuwm_config(self.cuwm_config) | {"prompt_set": PROMPT_SET})
            if self.selection_input in SIMULATED_SELECTION_INPUTS
            else None
        )
        self._belief_tracker = (
            build_belief_tracker(load_belief_config(self.belief_config))
            if self.belief_config is not None
            else None
        )

    def reset(self) -> None:
        """Reset task history and belief after the environment has been reset."""
        self.actions = []
        self.screenshots = []
        self.belief = None
        self.pending_transition = None

    def _track_belief(self, instruction: str, screenshot: bytes) -> dict:
        if self._belief_tracker is None:
            return {}
        with span("belief", SpanType.CHAIN, inputs={"step": len(self.actions)}) as belief_span:
            if self.belief is None:
                self.belief, belief_trace = self._belief_tracker.initialize(screenshot, instruction)
            elif self.pending_transition is not None:
                self.belief, belief_trace = self._belief_tracker.update(
                    self.belief, self.pending_transition, screenshot, instruction
                )
                self.pending_transition = None
            else:
                belief_trace = {}
            belief_span.outputs = {"mode": self._belief_tracker.mode} | asdict(self.belief)
        return {"belief": asdict(self.belief), "belief_update": belief_trace}

    def _render_belief_for(self, target: str) -> str | None:
        if self._belief_tracker is None or self.belief is None or target not in self.belief_targets:
            return None
        return self._belief_tracker.render_belief(self.belief)

    def _build_history_content(self) -> list[dict]:
        if self.history_n == 0:
            return []
        first_index = max(0, len(self.actions) - self.history_n)
        content: list[dict] = []
        for index in range(first_index, len(self.actions)):
            step_text = render(
                f"{PROMPT_SET}/history_step.j2", step=index + 1, action=self.actions[index]
            )
            content.append(build_image_content(self.screenshots[index]))
            content.append({"type": "text", "text": step_text})
        return content

    def _build_current_content(self, processed_image: str) -> list[dict]:
        return [
            {"type": "text", "text": render(f"{PROMPT_SET}/current_screenshot.j2")},
            build_image_content(processed_image),
        ]

    def _build_generation_messages(
        self,
        instruction: str,
        processed_image: str,
        computer_use_tool: dict,
        belief: str | None,
    ) -> list[dict]:
        system_prompt = render(
            f"{PROMPT_SET}/action_option_generation.j2",
            has_history=self.history_n > 0,
            instruction=instruction,
            actions=computer_use_tool,
            num_options=self.num_options,
            belief=belief,
        )
        content = [*self._build_history_content(), *self._build_current_content(processed_image)]
        return [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content},
        ]

    def _build_selection_messages(
        self,
        instruction: str,
        processed_image: str,
        simulations: list[tuple[dict, str | None, str | None]],
        belief: str | None,
    ) -> list[dict]:
        system_prompt = render(
            f"{PROMPT_SET}/action_selection.j2",
            has_history=self.history_n > 0,
            instruction=instruction,
            num_options=len(simulations),
            belief=belief,
            selection_input=self.selection_input,
        )
        has_text = self.selection_input in ("text", "image_text")
        has_image = self.selection_input in ("image", "image_text")
        content = [*self._build_history_content(), *self._build_current_content(processed_image)]
        for index, (candidate, transition, predicted_image) in enumerate(simulations, start=1):
            option_text = render(
                f"{PROMPT_SET}/action_option.j2",
                index=index,
                action=candidate["tool_call"],
                transition=transition if has_text else None,
                has_image=has_image,
            )
            content.append({"type": "text", "text": option_text})
            if has_image and predicted_image is not None:
                content.append(build_image_content(predicted_image))
        return [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content},
        ]

    def _simulate_candidates(
        self,
        world_model: CUWM,
        screenshot: bytes,
        candidates: list[dict],
        belief: str | None,
    ) -> list[tuple[dict, str | None, str | None]]:
        simulations = []
        for index, candidate in enumerate(candidates, start=1):
            logger.info(
                "Simulating candidate %d/%d: %s", index, len(candidates), candidate["action"]
            )
            action = json.dumps(candidate["tool_call"])
            try:
                if self.selection_input == "text":
                    transition = world_model.generate_text_desc(
                        screenshot, action, gui_description=candidate["action"], belief=belief
                    )
                    predicted_image = None
                else:
                    prediction = world_model.predict(
                        screenshot, action, gui_description=candidate["action"], belief=belief
                    )
                    transition = prediction.text_description
                    predicted_image = process_image(prediction.predicted_screenshot)
            except TruncatedResponseError as error:
                logger.warning("Dropping candidate %d/%d: %s", index, len(candidates), error)
                continue
            simulations.append((candidate, transition, predicted_image))
        return simulations

    def parse_candidates(
        self, response: str, computer_use_tool: dict, coordinate_space: tuple[int, int]
    ) -> list[dict]:
        """Extract valid candidate actions from the JSON array returned by the policy.

        Elements that do not match build_option_schema are logged and skipped. A literal `\\n`
        in typed text, which the policy writes when it escapes a newline twice, becomes a newline.
        An element whose tool call equals an earlier candidate's tool call is skipped, so each
        distinct action is simulated once. At most `num_options` candidates are kept.

        Args:
            response: Raw completion text of the action option generation request.
            computer_use_tool: Tool definition shown to the policy.
            coordinate_space: Width and height of the coordinate frame stated to the policy.

        Returns:
            Candidates with `thoughts`, `action`, and `tool_call` keys, in generation order.
        """
        match = re.search(r"\[.*\]", response, re.DOTALL)
        try:
            options = json.loads(match[0] if match else "")
        except json.JSONDecodeError as error:
            logger.error("Failed to parse candidate actions: %s", error)
            return []

        option_schema = build_option_schema(computer_use_tool, coordinate_space)
        candidates = []
        for option in options:
            try:
                jsonschema.validate(option, option_schema)
            except jsonschema.ValidationError as error:
                logger.warning("Skipping invalid candidate action %s: %s", option, error.message)
                continue
            arguments = option["tool_call"]["arguments"]
            if "text" in arguments:
                arguments = arguments | {"text": arguments["text"].replace("\\n", "\n")}
            tool_call = {"name": option["tool_call"]["name"], "arguments": arguments}
            # O(n^2), but n is small, so simplicity is preferred
            if any(candidate["tool_call"] == tool_call for candidate in candidates):
                logger.info("Skipping duplicate candidate tool call %s", tool_call)
                continue
            candidates.append(
                {
                    "thoughts": option.get("thoughts", ""),
                    "action": option["action"].strip(),
                    "tool_call": tool_call,
                }
            )
        return candidates[: self.num_options]

    def parse_selection(self, response: str, num_candidates: int) -> int | None:
        """Extract the zero-based index of the selected candidate.

        Args:
            response: Raw completion text of the action selection request.
            num_candidates: Number of candidates shown to the policy.

        Returns:
            Zero-based candidate index, or None when the response has no valid `action_idx`.
        """
        match = re.search(r"\{.*\}", response, re.DOTALL)
        selection_schema = {
            "type": "object",
            "required": ["action_idx"],
            "properties": {
                "action_idx": {"type": "integer", "minimum": 1, "maximum": num_candidates}
            },
        }
        try:
            selection = json.loads(match[0] if match else "")
            jsonschema.validate(selection, selection_schema)
        except json.JSONDecodeError as error:
            logger.error("Failed to parse action selection: %s", error)
            return None
        except jsonschema.ValidationError as error:
            logger.error("Invalid action selection: %s", error.message)
            return None
        return int(selection["action_idx"]) - 1

    def predict(self, instruction: str, observation: dict) -> tuple[str, list[str]]:
        """Generate candidates, simulate them with CUWM, and return the selected action.

        Generate up to `num_options` candidate tool calls from the current screenshot, task
        instruction, and recent history. For each candidate, CUWM predicts a textual transition
        and, unless `selection_input` is `text`, renders the predicted next screenshot. A
        candidate whose transition stops at the token limit is dropped. The policy then selects
        one candidate from the predictions named by `selection_input`, which is converted into
        PyAutoGUI commands. With `actions`, the selector sees only the candidate actions, and
        with `none` the first candidate is executed. A single remaining candidate is executed
        without simulation or selection. A step whose candidates or selection cannot be parsed,
        or whose every simulation is dropped, returns no commands and leaves history intact.

        With belief tracking, the step first initializes the belief from the first screenshot,
        or updates it with the previously executed action and the current screenshot, and
        records the resulting belief b_t with the tracker mode as a `belief` span. Every
        candidate is simulated with the same belief, so hypothetical actions never change it.
        The selected action and its predicted transition, if any, are kept for the next update.

        Args:
            instruction: Task instruction to execute.
            observation: Environment observation containing screenshot bytes.

        Returns:
            JSON trace of candidates, predicted transitions, selection, and belief, and ordered
            commands. When no candidate is valid, the trace is the raw generation response, or
            a JSON object holding it and the belief when a belief is tracked.
        """
        processed_image, original_size, processed_size = prepare_screenshot(
            observation["screenshot"]
        )
        screenshot = base64.b64decode(processed_image)
        belief_trace = self._track_belief(instruction, screenshot)
        policy_belief = self._render_belief_for("policy")
        world_model_belief = self._render_belief_for("world_model")
        computer_use_tool = build_computer_use_tool(
            self.coordinate_type, *processed_size, allow_scroll_path=True
        )
        generation_response = request_chat_completion(
            self._client,
            self._build_generation_messages(
                instruction, processed_image, computer_use_tool, policy_belief
            ),
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        coordinate_space = (
            processed_size if self.coordinate_type == "absolute" else RELATIVE_COORDINATE_SPACE
        )
        candidates = self.parse_candidates(generation_response, computer_use_tool, coordinate_space)
        if not candidates:
            if belief_trace:
                return json.dumps({"generation": generation_response} | belief_trace, indent=2), []
            return generation_response, []

        simulations = (
            self._simulate_candidates(self._world_model, screenshot, candidates, world_model_belief)
            if self._world_model is not None and len(candidates) > 1
            else [(candidate, None, None) for candidate in candidates]
        )
        selection_response = None
        selected_index = 0 if simulations else None
        if len(simulations) > 1 and self.selection_input != "none":
            selection_response = request_chat_completion(
                self._client,
                self._build_selection_messages(
                    instruction, processed_image, simulations, policy_belief
                ),
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
            )
            selected_index = self.parse_selection(selection_response, len(simulations))
        trace = json.dumps(
            {
                "candidates": [
                    candidate | {"transition": transition}
                    for candidate, transition, _ in simulations
                ],
                "selection": selection_response,
            }
            | belief_trace,
            indent=2,
        )
        if selected_index is None:
            return trace, []

        selected, selected_transition, _ = simulations[selected_index]
        self.screenshots.append(processed_image)
        self.actions.append(selected["tool_call"])
        if self._belief_tracker is not None:
            self.pending_transition = ExecutedTransition(
                step=len(self.actions),
                screenshot=screenshot,
                tool_call=selected["tool_call"],
                action=selected["action"],
                predicted_transition=selected_transition,
            )
        return trace, convert_tool_call_to_pyautogui(
            {"action": selected["tool_call"]["name"]} | selected["tool_call"]["arguments"],
            self.coordinate_type,
            original_size,
            processed_size,
        )
