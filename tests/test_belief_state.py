import dataclasses

import jsonschema
import pytest

from belief.state import (
    OPERATIONS_SCHEMA,
    VERIFICATION_SCHEMA,
    BeliefState,
    Claim,
    Evidence,
    apply_operations,
)

CLIPBOARD_UPSERT = {
    "op": "upsert",
    "entity": "clipboard",
    "attribute": "contents",
    "value": "Cells A1:C10 from report.ods",
    "certainty": "likely",
    "evidence": {"source": "executed_action", "description": "Ctrl+C with selected cells"},
}


def test_upsert_adds_a_claim_with_evidence_stamped_at_the_step() -> None:
    """Record the claim with its evidence step set by the tracker, not by the model."""
    belief = apply_operations(BeliefState(), [CLIPBOARD_UPSERT], step=3)
    assert belief == BeliefState(
        step=3,
        claims=(
            Claim(
                "clipboard",
                "contents",
                "Cells A1:C10 from report.ods",
                "likely",
                Evidence(3, "executed_action", "Ctrl+C with selected cells"),
            ),
        ),
    )


def test_upsert_replaces_the_claim_with_the_same_key_in_place() -> None:
    """Keep one claim per entity and attribute, at the position where it first appeared."""
    desktop = {
        "op": "upsert",
        "entity": "desktop",
        "attribute": "active_application",
        "value": "LibreOffice Calc",
        "certainty": "certain",
        "evidence": {"source": "observation", "description": "Calc window is visible"},
    }
    belief = apply_operations(BeliefState(), [CLIPBOARD_UPSERT, desktop], step=3)
    replacement = CLIPBOARD_UPSERT | {"value": "Annual report", "certainty": "certain"}
    updated = apply_operations(belief, [replacement], step=5)
    assert [(claim.entity, claim.value) for claim in updated.claims] == [
        ("clipboard", "Annual report"),
        ("desktop", "LibreOffice Calc"),
    ]
    assert updated.claims[0].evidence == Evidence(
        5, "executed_action", "Ctrl+C with selected cells"
    )
    assert updated.claims[1].evidence == Evidence(3, "observation", "Calc window is visible")


def test_invalidate_keeps_an_explicit_unknown_claim() -> None:
    """Turn a stale claim into a gap instead of silently forgetting it."""
    saved = {
        "op": "upsert",
        "entity": "document:report.odt",
        "attribute": "saved",
        "value": "true",
        "certainty": "certain",
        "evidence": {"source": "observation", "description": "Save dialog closed"},
    }
    belief = apply_operations(BeliefState(), [saved], step=2)
    invalidated = apply_operations(
        belief,
        [{"op": "invalidate", "entity": "document:report.odt", "attribute": "saved"}],
        step=4,
    )
    assert invalidated.claims == (Claim("document:report.odt", "saved", None, "unknown", None),)


def test_invalidate_of_an_unknown_claim_records_the_gap() -> None:
    """Treat invalidating a claim that does not exist as recording it as unknown."""
    belief = apply_operations(
        BeliefState(),
        [{"op": "invalidate", "entity": "file:/tmp/a", "attribute": "exists", "evidence": None}],
        step=1,
    )
    assert belief.claims == (Claim("file:/tmp/a", "exists", None, "unknown", None),)


def test_non_string_values_are_stored_as_json_text() -> None:
    """Keep claim values textual when the model returns a number or boolean."""
    operations = [
        CLIPBOARD_UPSERT | {"entity": "document", "attribute": "saved", "value": True},
        CLIPBOARD_UPSERT | {"entity": "sheet", "attribute": "rows", "value": 10},
        CLIPBOARD_UPSERT | {"entity": "sheet", "attribute": "name", "value": None},
    ]
    belief = apply_operations(BeliefState(), operations, step=1)
    assert [claim.value for claim in belief.claims] == ["true", "10", None]


def test_apply_operations_leaves_the_prior_belief_unchanged() -> None:
    """Return a new belief so that earlier states, and simulations, cannot be altered."""
    prior = apply_operations(BeliefState(), [CLIPBOARD_UPSERT], step=1)
    apply_operations(prior, [CLIPBOARD_UPSERT | {"value": "other"}], step=2)
    assert prior.step == 1
    assert prior.claims[0].value == "Cells A1:C10 from report.ods"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(prior, "claims", ())


def test_free_text_is_carried_through_structured_updates() -> None:
    """Preserve the text field, which only the free-form mode replaces."""
    belief = apply_operations(BeliefState(text="note"), [], step=2)
    assert belief == BeliefState(step=2, text="note")


@pytest.mark.parametrize(
    "operation",
    [
        CLIPBOARD_UPSERT | {"certainty": "probable"},
        CLIPBOARD_UPSERT | {"evidence": {"source": "prediction", "description": "x"}},
        CLIPBOARD_UPSERT | {"op": "delete"},
        CLIPBOARD_UPSERT | {"entity": " "},
        {key: value for key, value in CLIPBOARD_UPSERT.items() if key != "certainty"},
        {key: value for key, value in CLIPBOARD_UPSERT.items() if key != "evidence"},
        {"op": "invalidate", "entity": "clipboard"},
    ],
)
def test_operations_schema_rejects_invalid_operations(operation: dict) -> None:
    """Reject unknown certainty levels, evidence sources, operations, and missing fields."""
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"operations": [operation]}, OPERATIONS_SCHEMA)


def test_operations_schema_accepts_valid_operations() -> None:
    """Accept upserts with evidence and invalidations without it."""
    jsonschema.validate(
        {
            "operations": [
                CLIPBOARD_UPSERT,
                {"op": "invalidate", "entity": "document:report.odt", "attribute": "saved"},
            ]
        },
        OPERATIONS_SCHEMA,
    )


@pytest.mark.parametrize(
    "verification",
    [
        {"outcome": "unclear"},
        {
            "outcome": "confirmed",
            "confirmed_changes": [],
            "contradicted_changes": [],
            "unobservable_changes": [],
        },
        {
            "outcome": "confirmed",
            "confirmed_changes": [1],
            "contradicted_changes": [],
            "unobservable_changes": [],
            "unexpected_changes": [],
        },
    ],
)
def test_verification_schema_rejects_incomplete_results(verification: dict) -> None:
    """Require a known outcome and all four lists of change descriptions."""
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(verification, VERIFICATION_SCHEMA)
