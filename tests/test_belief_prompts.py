import json
import re
from importlib.resources import files

import jsonschema
import pytest
from jinja2 import UndefinedError

from belief.state import CERTAINTY_LEVELS, EVIDENCE_SOURCES, OPERATIONS_SCHEMA
from prompts import render

ACTION = {"name": "key", "arguments": {"keys": ["ctrl", "c"]}}
CONTEXTS = {
    "initialize": {"instruction": "<g>", "structured": True},
    "update": {
        "instruction": "<g>",
        "structured": True,
        "belief": "<b>",
        "action": ACTION,
        "action_description": "<d>",
        "verification": None,
    },
    "verify": {"action": ACTION, "action_description": "<d>", "predicted_transition": "<p>"},
    "belief_state": {"structured": True, "claims": [], "text": ""},
    "policy_belief": {"belief": "<b>"},
}


def extract_json_examples(prompt: str) -> list[dict]:
    """Parse every fenced JSON example of a prompt."""
    return [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", prompt, re.DOTALL)]


@pytest.mark.parametrize("name", CONTEXTS)
def test_templates_are_package_resources(name: str) -> None:
    """Load each template from the package, independent of the working directory."""
    assert files("prompts").joinpath("templates", "belief", f"{name}.j2").is_file()


@pytest.mark.parametrize("name", [name for name in CONTEXTS if name != "belief_state"])
def test_templates_require_every_variable(name: str) -> None:
    """Reject a missing variable through Jinja2 StrictUndefined."""
    for missing in CONTEXTS[name]:
        context = {key: value for key, value in CONTEXTS[name].items() if key != missing}
        expected_error = (
            (TypeError, "StrictUndefined") if missing == "action" else (UndefinedError, missing)
        )
        with pytest.raises(expected_error[0], match=expected_error[1]):
            render(f"belief/{name}.j2", **context)


@pytest.mark.parametrize("name", ["initialize", "update"])
def test_structured_examples_are_valid_operations(name: str) -> None:
    """Show only operation examples that the tracker accepts, with literal JSON braces."""
    prompt = render(f"belief/{name}.j2", **CONTEXTS[name])
    [example] = extract_json_examples(prompt.split("Example:", 1)[1])
    jsonschema.validate(example, OPERATIONS_SCHEMA)
    assert all(f'"{level}"' in prompt for level in CERTAINTY_LEVELS)
    assert all(f'"{source}"' in prompt for source in EVIDENCE_SOURCES)


@pytest.mark.parametrize("name", ["initialize", "update"])
def test_freeform_prompts_ask_for_text_without_claim_rules(name: str) -> None:
    """Request a plain paragraph and omit the structured output format."""
    prompt = render(f"belief/{name}.j2", **CONTEXTS[name] | {"structured": False})
    assert "one short paragraph of plain text" in prompt
    assert '"operations"' not in prompt
    assert "atomic claims" not in prompt


def test_update_includes_the_verification_only_when_given() -> None:
    """Add the verification evidence rules for the EVU mode alone."""
    verification = {
        "outcome": "confirmed",
        "confirmed_changes": [],
        "contradicted_changes": [],
        "unobservable_changes": ["The clipboard holds {{ x }}"],
        "unexpected_changes": [],
    }
    without = render("belief/update.j2", **CONTEXTS["update"])
    with_verification = render(
        "belief/update.j2", **CONTEXTS["update"] | {"verification": verification}
    )
    assert "verifier" not in without
    assert json.dumps(verification, ensure_ascii=False) in with_verification
    assert "Record confirmed changes with" in with_verification


def test_verify_example_has_the_required_keys() -> None:
    """Show a verification example that matches the verification schema."""
    prompt = render("belief/verify.j2", **CONTEXTS["verify"])
    examples = extract_json_examples(prompt)
    assert examples[0] == ACTION
    assert set(examples[1]) == {
        "outcome",
        "confirmed_changes",
        "contradicted_changes",
        "unobservable_changes",
        "unexpected_changes",
    }
    assert "Predicted outcome, written by a world model" in prompt


def test_inserted_text_is_not_interpreted_as_a_template() -> None:
    """Keep Jinja-like and JSON text literal in instructions, beliefs, and predictions."""
    literal = 'Type {{ literal }} and {"key": [1]} {% raw %}'
    prompt = render(
        "belief/update.j2",
        **CONTEXTS["update"] | {"instruction": literal, "belief": literal},
    )
    assert prompt.count(literal) == 2
    verify = render("belief/verify.j2", **CONTEXTS["verify"] | {"predicted_transition": literal})
    assert literal in verify
