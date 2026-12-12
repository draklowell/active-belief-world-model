import json
from dataclasses import replace
from pathlib import Path

import pytest

from belief import config as belief_config
from belief.config import build_belief_tracker, load_belief_config
from belief.state import BeliefState, Claim, Evidence
from belief.tracker import BeliefTracker, ExecutedTransition, parse_json_response
from experiment_log import ModelRole
from world_models.backends.openai_text import OpenAITextModel

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION = "Copy the table from report.ods into the Writer document."
BEFORE = b"screenshot-before"
AFTER = b"screenshot-after"
PREDICTED_TRANSITION = "The selected cells A1:C10 stay highlighted."
TRANSITION = ExecutedTransition(
    step=2,
    screenshot=BEFORE,
    tool_call={"name": "key", "arguments": {"keys": ["ctrl", "c"]}},
    action="Press Ctrl+C to copy the selected cells.",
    predicted_transition=PREDICTED_TRANSITION,
)
PRIOR = BeliefState(
    step=1,
    claims=(
        Claim(
            "selection",
            "range",
            "A1:C10",
            "certain",
            Evidence(1, "observation", "Cells are highlighted"),
        ),
    ),
)
CLIPBOARD_OPERATIONS = {
    "operations": [
        {
            "op": "upsert",
            "entity": "clipboard",
            "attribute": "contents",
            "value": "Cells A1:C10",
            "certainty": "likely",
            "evidence": {"source": "executed_action", "description": "Ctrl+C on a selection"},
        }
    ]
}
VERIFICATION = {
    "outcome": "confirmed",
    "confirmed_changes": ["Cells A1:C10 remain selected"],
    "contradicted_changes": [],
    "unobservable_changes": ["The clipboard contains the selected cells"],
    "unexpected_changes": [],
}


class RecordingTextModel:
    """Multimodal text substitute returning queued responses and recording requests."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.requests: list[tuple[list[bytes], str]] = []

    def generate_from_images(
        self, screenshots: list[bytes], prompt: str, *, system_prompt: str
    ) -> str:
        """Record the screenshots and prompt and return the next queued response."""
        self.requests.append((screenshots, prompt))
        return self.responses.pop(0)


def test_structured_initialization_applies_observed_claims_at_step_zero() -> None:
    """Build the first belief from one screenshot and the task instruction."""
    response = f"```json\n{json.dumps(CLIPBOARD_OPERATIONS)}\n```"
    text_model = RecordingTextModel([response])
    belief, trace = BeliefTracker(text_model, "structured").initialize(AFTER, INSTRUCTION)
    assert belief.step == 0
    assert belief.claims[0].value == "Cells A1:C10"
    assert belief.claims[0].evidence == Evidence(0, "executed_action", "Ctrl+C on a selection")
    [(screenshots, prompt)] = text_model.requests
    assert screenshots == [AFTER]
    assert INSTRUCTION in prompt
    assert '"operations"' in prompt
    assert trace == {"initialize_response": response}


def test_freeform_initialization_keeps_the_response_as_text() -> None:
    """Store the free-form belief verbatim without parsing JSON."""
    text_model = RecordingTextModel(["LibreOffice Calc is in focus (certain)."])
    belief, _ = BeliefTracker(text_model, "freeform").initialize(AFTER, INSTRUCTION)
    assert belief == BeliefState(text="LibreOffice Calc is in focus (certain).")
    assert '"operations"' not in text_model.requests[0][1]


@pytest.mark.parametrize("mode", ["structured", "evu"])
def test_unparseable_initialization_starts_from_an_empty_belief(mode: str) -> None:
    """Start without claims, rather than failing the task, when the response is invalid."""
    text_model = RecordingTextModel(["I cannot tell."])
    belief, trace = BeliefTracker(text_model, mode).initialize(AFTER, INSTRUCTION)
    assert belief == BeliefState()
    assert trace == {"initialize_response": "I cannot tell."}


def test_structured_update_sends_both_screenshots_without_verification() -> None:
    """Update from the prior belief, the executed action, and the observations around it."""
    text_model = RecordingTextModel([json.dumps(CLIPBOARD_OPERATIONS)])
    tracker = BeliefTracker(text_model, "structured")
    belief, trace = tracker.update(PRIOR, TRANSITION, AFTER, INSTRUCTION)
    assert [claim.entity for claim in belief.claims] == ["selection", "clipboard"]
    assert belief.step == 2
    assert belief.claims[1].evidence == Evidence(2, "executed_action", "Ctrl+C on a selection")
    [(screenshots, prompt)] = text_model.requests
    assert screenshots == [BEFORE, AFTER]
    assert tracker.render_belief(PRIOR) in prompt
    assert '{"name": "key", "arguments": {"keys": ["ctrl", "c"]}}' in prompt
    assert PREDICTED_TRANSITION not in prompt
    assert "verifier" not in prompt
    assert set(trace) == {"update_response"}


def test_evu_verifies_the_prediction_before_updating() -> None:
    """Reuse the world-model prediction of the executed action as the Estimate step."""
    text_model = RecordingTextModel([json.dumps(VERIFICATION), json.dumps(CLIPBOARD_OPERATIONS)])
    belief, trace = BeliefTracker(text_model, "evu").update(PRIOR, TRANSITION, AFTER, INSTRUCTION)
    (verify_images, verify_prompt), (update_images, update_prompt) = text_model.requests
    assert verify_images == update_images == [BEFORE, AFTER]
    assert PREDICTED_TRANSITION in verify_prompt
    assert INSTRUCTION not in verify_prompt
    assert json.dumps(VERIFICATION) in update_prompt
    assert PREDICTED_TRANSITION not in update_prompt
    assert trace["verification"] == VERIFICATION
    assert set(trace) == {"verification_response", "verification", "update_response"}
    assert belief.claims[1].value == "Cells A1:C10"


def test_evu_updates_without_verification_when_the_action_was_not_simulated() -> None:
    """Update as structured mode when no world-model prediction exists to verify."""
    text_model = RecordingTextModel([json.dumps(CLIPBOARD_OPERATIONS)])
    transition = replace(TRANSITION, predicted_transition=None)
    belief, trace = BeliefTracker(text_model, "evu").update(PRIOR, transition, AFTER, INSTRUCTION)
    [(screenshots, prompt)] = text_model.requests
    assert screenshots == [BEFORE, AFTER]
    assert "verifier" not in prompt
    assert set(trace) == {"update_response"}
    assert belief.claims[1].value == "Cells A1:C10"


def test_evu_keeps_the_prior_belief_when_verification_is_unparseable() -> None:
    """Skip the update, instead of updating without evidence, when verification fails."""
    text_model = RecordingTextModel(['{"outcome": "unclear"}'])
    belief, trace = BeliefTracker(text_model, "evu").update(PRIOR, TRANSITION, AFTER, INSTRUCTION)
    assert belief is PRIOR
    assert trace["verification"] is None
    assert len(text_model.requests) == 1


@pytest.mark.parametrize("mode", ["structured", "evu"])
def test_unparseable_update_keeps_the_prior_belief(mode: str) -> None:
    """Keep the prior belief, including its step, when the update cannot be applied."""
    responses = ([json.dumps(VERIFICATION)] if mode == "evu" else []) + ["not json"]
    tracker = BeliefTracker(RecordingTextModel(responses), mode)
    belief, trace = tracker.update(PRIOR, TRANSITION, AFTER, INSTRUCTION)
    assert belief is PRIOR
    assert trace["update_response"] == "not json"


def test_freeform_update_replaces_the_text() -> None:
    """Rewrite the free-form belief as a whole, as in the naive recursive baseline."""
    text_model = RecordingTextModel(["The clipboard likely holds cells A1:C10."])
    tracker = BeliefTracker(text_model, "freeform")
    belief, _ = tracker.update(BeliefState(text="Calc is open."), TRANSITION, AFTER, INSTRUCTION)
    assert belief == BeliefState(step=2, text="The clipboard likely holds cells A1:C10.")
    assert "Belief before the action:\nCalc is open.\n" in text_model.requests[0][1]


def test_render_belief_matches_the_mode() -> None:
    """Render claims as JSON in structured modes and the text in free-form mode."""
    structured = BeliefTracker(RecordingTextModel([]), "structured")
    rendered = json.loads(structured.render_belief(PRIOR))
    assert rendered == [
        {
            "entity": "selection",
            "attribute": "range",
            "value": "A1:C10",
            "certainty": "certain",
            "evidence": {
                "step": 1,
                "source": "observation",
                "description": "Cells are highlighted",
            },
        }
    ]
    assert structured.render_belief(BeliefState()) == "No claims yet."
    freeform = BeliefTracker(RecordingTextModel([]), "freeform")
    assert freeform.render_belief(BeliefState(text="Calc is open.")) == "Calc is open."
    assert freeform.render_belief(BeliefState()) == "No belief yet."


def test_tracker_rejects_an_unknown_mode() -> None:
    """Fail at construction for a mode that is not implemented."""
    with pytest.raises(ValueError, match="mode"):
        BeliefTracker(RecordingTextModel([]), "bayesian")


def test_parse_json_response_extracts_the_object_from_surrounding_text() -> None:
    """Accept an object wrapped in prose or code fences and reject invalid objects."""
    schema = {"type": "object", "required": ["a"]}
    assert parse_json_response('Here:\n```json\n{"a": 1}\n```', schema) == {"a": 1}
    assert parse_json_response('{"b": 1}', schema) is None
    assert parse_json_response("no object", schema) is None


@pytest.mark.parametrize("name", ["belief.toml"])
def test_committed_belief_configuration_builds_a_tracker(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load the shipped configuration and compose the tracker with an OpenAI client."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://text.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "text-key")
    settings = load_belief_config(REPO_ROOT / "config" / name)
    tracker = build_belief_tracker(settings)
    assert tracker.mode == "evu"
    assert isinstance(tracker._text_model, OpenAITextModel)
    assert tracker._text_model.model == "qwen3-vl"
    assert tracker._text_model.max_tokens == 4096


@pytest.mark.parametrize(
    "contents, message",
    [('model = "qwen3-vl"\n', "mode"), ('mode = "evu"\n', "model"), ('mode = "x"\n', "mode")],
)
def test_belief_configuration_requires_mode_and_model(
    tmp_path: Path, contents: str, message: str
) -> None:
    """Reject a configuration without a known mode or a served model."""
    path = tmp_path / "belief.toml"
    path.write_text(contents)
    with pytest.raises(ValueError, match=message):
        load_belief_config(path)


def test_build_belief_tracker_passes_client_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass every option except the mode to the text client, recording the belief role."""
    received: list[dict] = []

    def build_client(**options: object) -> RecordingTextModel:
        """Record the client options."""
        received.append(options)
        return RecordingTextModel([])

    monkeypatch.setattr(belief_config, "OpenAITextModel", build_client)
    tracker = build_belief_tracker(
        {"mode": "freeform", "model": "qwen3-vl-belief", "max_tokens": 64}
    )
    assert tracker.mode == "freeform"
    assert received == [{"model": "qwen3-vl-belief", "max_tokens": 64, "role": ModelRole.BELIEF}]
