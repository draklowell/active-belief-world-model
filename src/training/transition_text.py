from training.prompt_templates import template_variables
from world_models.cuwm import render_transition_prompt


def required_textual_columns(prompt_set: str) -> tuple[str, ...]:
    """List the optional manifest columns the textual stage needs for a prompt set.

    Args:
        prompt_set: CUWM prompt template directory.

    Returns:
        `text_description` and `gui_description`, followed by `app_name` when the transition
        template uses it.
    """
    variables = template_variables(f"{prompt_set}/textual_state_transition.j2")
    return ("text_description", "gui_description") + (
        ("app_name",) if "app_name" in variables else ()
    )


def build_transition_messages(record: dict, prompt_set: str) -> list[dict]:
    """Build the chat messages that the CUWM textual client sends for one transition.

    The structure matches the OpenAI-compatible request of the inference client: an empty
    system message followed by one user message with the screenshot before the rendered
    transition prompt. The next screenshot and the annotated transition are never included.
    A record with a `belief` renders the prompt that the belief-conditioned agent sends; an
    absent, null, or empty belief renders the prompt without b_t.

    Args:
        record: Manifest record with `action`, `gui_description`, and optional `app_name` and
            rendered `belief`.
        prompt_set: CUWM prompt template directory.

    Returns:
        System and user messages in Hugging Face multimodal chat format, with an image
        placeholder for the current screenshot.
    """
    prompt = render_transition_prompt(
        prompt_set,
        record["action"],
        gui_description=record["gui_description"],
        app_name=record.get("app_name"),
        belief=record.get("belief"),
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": ""}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
    ]


def build_target_message(text_description: str) -> dict:
    """Build the assistant message supervised during fine-tuning.

    Surrounding whitespace is removed, as the inference client strips generated text.

    Args:
        text_description: Annotated transition description.

    Returns:
        Assistant message in Hugging Face multimodal chat format.
    """
    return {"role": "assistant", "content": [{"type": "text", "text": text_description.strip()}]}
