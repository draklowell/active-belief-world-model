import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import Protocol

import jsonschema

from belief.state import OPERATIONS_SCHEMA, VERIFICATION_SCHEMA, BeliefState, apply_operations
from prompts import render

logger = logging.getLogger(__name__)

BELIEF_MODES = ("freeform", "structured", "evu")


class MultimodalTextModel(Protocol):
    """Backend contract for generating text from a prompt and several screenshots."""

    def generate_from_images(
        self, screenshots: list[bytes], prompt: str, *, system_prompt: str
    ) -> str:
        """Generate text from screenshots attached in order before the prompt.

        Args:
            screenshots: Encoded images in the order the prompt refers to them.
            prompt: User instruction prepared by the belief tracker.
            system_prompt: Domain instructions prepared by the belief tracker.

        Returns:
            Generated text.
        """
        ...


@dataclass(frozen=True)
class ExecutedTransition:
    """Action that was actually executed, with the observation it was executed on.

    Attributes:
        step: Number of executed actions including this one.
        screenshot: Encoded screenshot on which the action was executed.
        tool_call: Executed tool call with an action `name` and its `arguments`.
        action: One-sentence description of the executed action.
        predicted_transition: World-model prediction of the action's outcome, made before
            execution, which the `evu` mode verifies, or None when the action was not simulated.
    """

    step: int
    screenshot: bytes
    tool_call: dict
    action: str
    predicted_transition: str | None


def parse_json_response(response: str, schema: dict) -> dict | None:
    """Extract the outermost JSON object from a response and validate it against a schema.

    Args:
        response: Raw completion text.
        schema: JSON schema the object must satisfy.

    Returns:
        The validated object, or None when the response has no valid object, which is logged.
    """
    match = re.search(r"\{.*\}", response, re.DOTALL)
    try:
        parsed = json.loads(match[0] if match else "")
        jsonschema.validate(parsed, schema)
    except json.JSONDecodeError as error:
        logger.error("Failed to parse belief response: %s", error)
        return None
    except jsonschema.ValidationError as error:
        logger.error("Invalid belief response: %s", error.message)
        return None
    return parsed


class BeliefTracker:
    """Prompt-based tracker of an approximate semantic belief about the environment state.

    The tracker turns real observations and executed actions into a new belief. Hypothetical
    candidate actions must never reach `update`, so that simulated outcomes cannot contaminate
    the belief. Three modes are available: `freeform` rewrites a text belief, `structured`
    applies delta operations to atomic claims, and `evu` first verifies the world model's
    prediction for the executed action against the observed outcome, then applies delta
    operations informed by that verification. When a response cannot be parsed, the prior
    belief is kept and the failure is logged and recorded in the trace.

    Args:
        text_model: Backend generating text from several screenshots and a prompt.
        mode: One of `BELIEF_MODES`.
    """

    def __init__(self, text_model: MultimodalTextModel, mode: str) -> None:
        if mode not in BELIEF_MODES:
            raise ValueError(f"Belief mode must be one of {BELIEF_MODES}, not {mode!r}.")
        self._text_model = text_model
        self.mode = mode

    @property
    def is_structured(self) -> bool:
        """Whether the belief is kept as atomic claims rather than free text."""
        return self.mode != "freeform"

    def render_belief(self, belief: BeliefState) -> str:
        """Render a belief as the text that conditions prompts.

        Args:
            belief: Belief to render.

        Returns:
            Claims as a JSON list in structured modes, or the free-form text.
        """
        return render(
            "belief/belief_state.j2",
            structured=self.is_structured,
            claims=[asdict(claim) for claim in belief.claims],
            text=belief.text,
        )

    def initialize(self, screenshot: bytes, instruction: str) -> tuple[BeliefState, dict]:
        """Build the initial belief from the first screenshot of a task.

        Args:
            screenshot: Encoded first screenshot, before any action is executed.
            instruction: Task instruction, which determines what state is relevant.

        Returns:
            Belief at step zero and a trace with the raw `initialize_response`.
        """
        prompt = render(
            "belief/initialize.j2", instruction=instruction, structured=self.is_structured
        )
        response = self._text_model.generate_from_images([screenshot], prompt, system_prompt="")
        trace = {"initialize_response": response}
        if not self.is_structured:
            return BeliefState(text=response), trace
        operations = parse_json_response(response, OPERATIONS_SCHEMA)
        if operations is None:
            return BeliefState(), trace
        return apply_operations(BeliefState(), operations["operations"], step=0), trace

    def update(
        self,
        belief: BeliefState,
        transition: ExecutedTransition,
        screenshot: bytes,
        instruction: str,
    ) -> tuple[BeliefState, dict]:
        """Update a belief with an executed action and the observation that followed it.

        Every mode sends the screenshots before and after the action with the prior belief. The
        `evu` mode first asks for a verification of the predicted outcome and passes it to the
        update request; a verification that cannot be parsed keeps the prior belief. An action
        without a prediction is not verified and updates the belief as in `structured` mode.

        Args:
            belief: Belief before the action.
            transition: Executed action and the screenshot it was executed on.
            screenshot: Encoded screenshot observed after the action.
            instruction: Task instruction, which determines what state is relevant.

        Returns:
            Updated belief and a trace with the raw responses and, in `evu` mode, the
            `verification` object or None.
        """
        screenshots = [transition.screenshot, screenshot]
        trace: dict = {}
        verification = None
        if self.mode == "evu" and transition.predicted_transition is not None:
            verify_prompt = render(
                "belief/verify.j2",
                action=transition.tool_call,
                action_description=transition.action,
                predicted_transition=transition.predicted_transition,
            )
            trace["verification_response"] = self._text_model.generate_from_images(
                screenshots, verify_prompt, system_prompt=""
            )
            verification = parse_json_response(trace["verification_response"], VERIFICATION_SCHEMA)
            trace["verification"] = verification
            if verification is None:
                return belief, trace

        update_prompt = render(
            "belief/update.j2",
            instruction=instruction,
            structured=self.is_structured,
            belief=self.render_belief(belief),
            action=transition.tool_call,
            action_description=transition.action,
            verification=verification,
        )
        response = self._text_model.generate_from_images(
            screenshots, update_prompt, system_prompt=""
        )
        trace["update_response"] = response
        if not self.is_structured:
            return BeliefState(step=transition.step, text=response), trace
        operations = parse_json_response(response, OPERATIONS_SCHEMA)
        if operations is None:
            return belief, trace
        return apply_operations(belief, operations["operations"], transition.step), trace
