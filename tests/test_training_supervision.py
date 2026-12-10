import re

import pytest

from training.config import TextualTrainingConfig, load_toml
from training.prompt_templates import fingerprint_template, template_variables
from training.runs import REPOSITORY_ROOT
from training.sequences import IGNORE_INDEX, build_completion_labels, pad_right
from training.transition_text import (
    build_target_message,
    build_transition_messages,
    required_textual_columns,
)
from world_models.cuwm import IMAGE_ATTACHMENT_MARKER, render_transition_prompt

END = 9
IMAGE = 7


def test_completion_labels_supervise_only_the_answer_and_end_token() -> None:
    """Ignore prompt and image tokens and template tokens after the end of the turn."""
    prompt = [1, 2, IMAGE, IMAGE, 3]
    completion = [4, 5, END, 6]
    labels = build_completion_labels(prompt + completion, completion, END, {IMAGE})
    assert labels == [IGNORE_INDEX] * 5 + [4, 5, END, IGNORE_INDEX]


@pytest.mark.parametrize(
    ("input_ids", "completion_ids", "message"),
    [
        ([1, 2, 4, END], [5, END], "not a suffix"),
        ([4, END], [4, END], "not a suffix"),
        ([1, 2, END, 6], [END, 6], "no supervised tokens"),
        ([1, 2, 4, 5], [4, 5], "no end-of-turn token"),
        ([1, 2, 4, IMAGE, END], [4, IMAGE, END], "excluded from supervision"),
    ],
)
def test_completion_labels_reject_invalid_examples(
    input_ids: list[int], completion_ids: list[int], message: str
) -> None:
    """Fail instead of training on misaligned, empty, unterminated, or visual targets."""
    with pytest.raises(ValueError, match=message):
        build_completion_labels(input_ids, completion_ids, END, {IMAGE})


def test_pad_right_handles_variable_lengths() -> None:
    """Pad every sequence to the longest one and accept an empty batch."""
    assert pad_right([[1, 2, 3], [4]], 0) == [[1, 2, 3], [4, 0, 0]]
    assert pad_right([], 0) == []


def test_transition_messages_match_the_inference_request() -> None:
    """Use an empty system turn and one user turn with the image before the CUWM prompt."""
    record = {
        "action": '{"name": "left_click", "arguments": {"coordinate": [10, 20]}}',
        "gui_description": "Click the File menu.",
        "app_name": None,
        "text_description": "SECRET TARGET",
        "next_screenshot": "next.png",
    }
    messages = build_transition_messages(record, "cuwm-qwen3vl")
    assert messages[0] == {"role": "system", "content": [{"type": "text", "text": ""}]}
    assert messages[1]["role"] == "user"
    assert messages[1]["content"][0] == {"type": "image"}
    prompt = messages[1]["content"][1]["text"]
    assert prompt == render_transition_prompt(
        "cuwm-qwen3vl", record["action"], gui_description=record["gui_description"]
    )
    assert IMAGE_ATTACHMENT_MARKER in prompt
    assert "SECRET TARGET" not in str(messages)
    assert "next.png" not in str(messages)


def test_target_message_strips_whitespace() -> None:
    """Supervise the annotation without surrounding whitespace, as inference strips output."""
    assert build_target_message("  The menu opens.\n") == {
        "role": "assistant",
        "content": [{"type": "text", "text": "The menu opens."}],
    }


def test_required_columns_follow_the_prompt_template() -> None:
    """Require an application name only for prompt sets whose template uses it."""
    assert required_textual_columns("cuwm") == ("text_description", "gui_description", "app_name")
    assert required_textual_columns("cuwm-qwen3vl") == ("text_description", "gui_description")


def test_template_fingerprints_follow_includes() -> None:
    """Fingerprint included wording, so both image templates share one fingerprint."""
    assert template_variables("cuwm-qwen3vl/image_preservation.j2") == {"text_description"}
    assert fingerprint_template("cuwm-qwen3vl/image_preservation.j2") == fingerprint_template(
        "cuwm/image_preservation.j2"
    )
    assert fingerprint_template("cuwm/textual_state_transition.j2") != fingerprint_template(
        "cuwm-qwen3vl/textual_state_transition.j2"
    )


def test_shipped_textual_target_modules_exclude_the_vision_tower() -> None:
    """Target only language-model projections, not similarly named vision modules."""
    config = TextualTrainingConfig.model_validate(
        load_toml(REPOSITORY_ROOT / "config" / "training" / "textual.toml")
    )
    pattern = re.compile(str(config.lora.target_modules))
    assert pattern.fullmatch("model.language_model.layers.3.self_attn.q_proj")
    assert pattern.fullmatch("model.language_model.layers.27.mlp.down_proj")
    assert not pattern.fullmatch("model.visual.blocks.0.attn.proj")
    assert not pattern.fullmatch("model.visual.merger.linear_fc1")
    assert not pattern.fullmatch("lm_head")
