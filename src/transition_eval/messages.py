import json

from prompts import render
from transition_eval.endpoint import build_image_part, build_messages, build_text_part
from transition_eval.steps import TrajectoryStep
from world_models.cuwm import render_transition_prompt

PROMPT_SET = "cuwm-qwen3vl"
JUDGE_TEMPLATE = "cuwm/transition_main_change_judge.j2"


def build_prediction_messages(
    screenshot: bytes,
    action: str,
    gui_description: str,
    *,
    belief: str | None = None,
    history: list[tuple[TrajectoryStep, bytes]] | None = None,
) -> list[dict]:
    """Build the textual world-model request for one transition.

    Without history the request equals the CUWM agent's textual request: an empty system
    message, then the current screenshot and the transition prompt, which includes the belief
    when one is given. With history, the earlier screenshots and executed actions precede the
    current screenshot in the format of the agent's policy history.

    Args:
        screenshot: Processed current screenshot.
        action: Executed tool call serialized as JSON text.
        gui_description: Description of the action.
        belief: Rendered belief b_t, or None.
        history: Earlier steps, oldest first, with their processed screenshots, or None.

    Returns:
        Chat messages in OpenAI format.
    """
    prompt = render_transition_prompt(
        PROMPT_SET, action, gui_description=gui_description, belief=belief
    )
    parts = []
    if history:
        parts.append(
            build_text_part(render(f"{PROMPT_SET}/transition_history.j2", num_steps=len(history)))
        )
        for step, step_screenshot in history:
            step_text = render(
                f"{PROMPT_SET}/history_step.j2", step=step.position + 1, action=step.tool_call
            )
            parts.extend([build_image_part(step_screenshot), build_text_part(step_text)])
        parts.append(build_text_part(render(f"{PROMPT_SET}/current_screenshot.j2")))
    parts.extend([build_image_part(screenshot), build_text_part(prompt)])
    return build_messages(parts)


def build_step_prediction_messages(
    step: TrajectoryStep, screenshot: bytes, belief: str | None
) -> list[dict]:
    """Build the textual world-model request for an executed history step.

    Args:
        step: Executed trajectory step.
        screenshot: Processed screenshot on which the step was executed.
        belief: Rendered belief before the step, or None.

    Returns:
        Chat messages in OpenAI format.
    """
    return build_prediction_messages(
        screenshot, json.dumps(step.tool_call), step.gui_description, belief=belief
    )


def build_judge_messages(reference: str, prediction: str) -> list[dict]:
    """Build the judge request comparing a prediction with a reference label.

    Args:
        reference: Teacher label of the transition.
        prediction: Predicted transition description.

    Returns:
        Chat messages in OpenAI format, without any condition identifier.
    """
    prompt = render(JUDGE_TEMPLATE, reference=reference, prediction=prediction)
    return build_messages([build_text_part(prompt)])
