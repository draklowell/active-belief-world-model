import json
from dataclasses import dataclass

CERTAINTY_LEVELS = ("certain", "likely", "uncertain", "unknown")
EVIDENCE_SOURCES = ("observation", "executed_action", "verification")
VERIFICATION_OUTCOMES = ("confirmed", "partially_confirmed", "contradicted")
CHANGE_CATEGORIES = (
    "confirmed_changes",
    "contradicted_changes",
    "unobservable_changes",
    "unexpected_changes",
)

EVIDENCE_SCHEMA = {
    "type": "object",
    "required": ["source", "description"],
    "properties": {
        "source": {"enum": list(EVIDENCE_SOURCES)},
        "description": {"type": "string"},
    },
}
OPERATIONS_SCHEMA = {
    "type": "object",
    "required": ["operations"],
    "properties": {
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["op", "entity", "attribute"],
                "properties": {
                    "op": {"enum": ["upsert", "invalidate"]},
                    "entity": {"type": "string", "pattern": r"\S"},
                    "attribute": {"type": "string", "pattern": r"\S"},
                    "value": {"type": ["string", "number", "boolean", "null"]},
                    "certainty": {"enum": list(CERTAINTY_LEVELS)},
                    "evidence": {"anyOf": [EVIDENCE_SCHEMA, {"type": "null"}]},
                },
                "if": {"properties": {"op": {"const": "upsert"}}},
                "then": {"required": ["value", "certainty", "evidence"]},
            },
        }
    },
}
VERIFICATION_SCHEMA = {
    "type": "object",
    "required": ["outcome", *CHANGE_CATEGORIES],
    "properties": {
        "outcome": {"enum": list(VERIFICATION_OUTCOMES)},
        **{
            category: {"type": "array", "items": {"type": "string"}}
            for category in CHANGE_CATEGORIES
        },
    },
}


@dataclass(frozen=True)
class Evidence:
    """Observation or action that supports a claim.

    Attributes:
        step: Number of executed actions when the evidence was observed; zero before the first.
        source: One of `EVIDENCE_SOURCES`.
        description: Short description of what supports the claim.
    """

    step: int
    source: str
    description: str


@dataclass(frozen=True)
class Claim:
    """Atomic belief about one attribute of one entity of the environment.

    Attributes:
        entity: Environment entity, such as `clipboard` or `document:report.odt`.
        attribute: Attribute or relation of the entity, such as `contents` or `saved`.
        value: Believed value, or None when the value is unknown.
        certainty: One of `CERTAINTY_LEVELS`.
        evidence: Latest evidence for the claim, or None when it has none.
    """

    entity: str
    attribute: str
    value: str | None
    certainty: str
    evidence: Evidence | None


@dataclass(frozen=True)
class BeliefState:
    """Immutable approximate belief about the partially observable environment state.

    Structured modes keep atomic claims and free-form mode keeps text. Being frozen, a belief
    cannot be changed by simulating hypothetical actions; only a new state replaces it.

    Attributes:
        step: Number of executed actions whose outcome the belief reflects.
        claims: Claims ordered by first appearance, unique by entity and attribute.
        text: Free-form belief description, empty in structured modes.
    """

    step: int = 0
    claims: tuple[Claim, ...] = ()
    text: str = ""


def apply_operations(belief: BeliefState, operations: list[dict], step: int) -> BeliefState:
    """Apply validated delta operations to a belief and return the resulting belief.

    An `upsert` adds a claim or replaces the claim with the same entity and attribute. An
    `invalidate` keeps the claim as an explicit gap with no value and `unknown` certainty.
    Evidence is stamped with `step`, and non-string values are stored as JSON text.

    Args:
        belief: Prior belief, which is left unchanged.
        operations: Operations matching the items of `OPERATIONS_SCHEMA`.
        step: Number of executed actions whose outcome the operations describe.

    Returns:
        New belief at `step` holding the updated claims.
    """
    claims = {(claim.entity, claim.attribute): claim for claim in belief.claims}
    for operation in operations:
        entity, attribute = operation["entity"], operation["attribute"]
        evidence = operation.get("evidence")
        stamped_evidence = (
            Evidence(step, evidence["source"], evidence["description"]) if evidence else None
        )
        if operation["op"] == "upsert":
            value = operation["value"]
            claims[entity, attribute] = Claim(
                entity,
                attribute,
                value if value is None or isinstance(value, str) else json.dumps(value),
                operation["certainty"],
                stamped_evidence,
            )
        else:
            claims[entity, attribute] = Claim(entity, attribute, None, "unknown", stamped_evidence)
    return BeliefState(step=step, claims=tuple(claims.values()), text=belief.text)
