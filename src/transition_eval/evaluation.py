import asyncio
import json
import logging
import random
from dataclasses import asdict

from transition_eval.config import BELIEF_CONDITIONS, CONDITIONS
from transition_eval.endpoint import ChatEndpoint, JsonlWriter
from transition_eval.messages import build_judge_messages, build_prediction_messages
from transition_eval.steps import EvaluationItem, FrameStore, TrajectoryStep

logger = logging.getLogger(__name__)

JUDGE_SCORES = (0, 0.5, 1)
CONTROLS = ("label_self", "label_other")


def index_beliefs(records: list[dict]) -> dict[tuple[str, str, int], str]:
    """Index rendered beliefs by trajectory, mode and step.

    Args:
        records: Belief records from the replay stage.

    Returns:
        Rendered belief b_t for each trajectory identifier, mode and step t.
    """
    return {
        (record["trajectory_id"], record["mode"], record["step"]): record["rendered_belief"]
        for record in records
    }


def build_condition_messages(
    condition: str,
    item: EvaluationItem,
    trajectories: dict[str, list[TrajectoryStep]],
    frames: FrameStore,
    beliefs: dict[tuple[str, str, int], str],
    history_steps: int,
) -> tuple[list[dict], str | None, int]:
    """Build the textual world-model request of one item in one condition.

    Args:
        condition: Condition name from CONDITIONS.
        item: Evaluation item.
        trajectories: Trajectory identifiers mapped to their steps.
        frames: Reader of processed screenshots.
        beliefs: Rendered beliefs from index_beliefs.
        history_steps: Number of earlier steps shown in the raw-history condition.

    Returns:
        Chat messages, the rendered belief or None, and the number of history steps shown.
    """
    belief = (
        beliefs[item.trajectory_id, condition, item.position]
        if condition in BELIEF_CONDITIONS
        else None
    )
    history = (
        [
            (step, frames.load(step.image))
            for step in trajectories[item.trajectory_id][
                max(0, item.position - history_steps) : item.position
            ]
        ]
        if condition == "raw_history"
        else []
    )
    messages = build_prediction_messages(
        frames.load_item_screenshot(item),
        item.action,
        item.gui_description,
        belief=belief,
        history=history,
    )
    return messages, belief, len(history)


async def generate_predictions(
    items: list[EvaluationItem],
    trajectories: dict[str, list[TrajectoryStep]],
    frames: FrameStore,
    beliefs: dict[tuple[str, str, int], str],
    policy_endpoint: ChatEndpoint,
    history_steps: int,
    writer: JsonlWriter,
    existing: list[dict],
) -> None:
    """Predict the transition of every item in every condition with the same decoding.

    Items already recorded for a condition are skipped, so the stage resumes. A belief
    condition fails with a KeyError when the replay stage has not produced the item's b_t.

    Args:
        items: Evaluation items.
        trajectories: Trajectory identifiers mapped to their steps.
        frames: Reader of processed screenshots.
        beliefs: Rendered beliefs from index_beliefs.
        policy_endpoint: Endpoint of the textual world model.
        history_steps: Number of earlier steps shown in the raw-history condition.
        writer: Destination of the prediction records.
        existing: Prediction records already written.
    """
    done = {(record["condition"], record["sample_id"]) for record in existing}

    async def predict(condition: str, item: EvaluationItem) -> None:
        messages, belief, shown_steps = build_condition_messages(
            condition, item, trajectories, frames, beliefs, history_steps
        )
        completion = await policy_endpoint.complete(messages)
        writer.append(
            {
                "condition": condition,
                "sample_id": item.sample_id,
                "trajectory_id": item.trajectory_id,
                "step_id": item.step_id,
                "history_steps": shown_steps,
                "belief_characters": len(belief) if belief is not None else None,
                "prediction": completion.text,
                "finish_reason": completion.finish_reason,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
            }
        )

    pending = [
        (condition, item)
        for condition in CONDITIONS
        for item in items
        if (condition, item.sample_id) not in done
    ]
    logger.info("Requesting %d predictions", len(pending))
    await asyncio.gather(*(predict(condition, item) for condition, item in pending))


def parse_judgment(response: str) -> tuple[float, str] | None:
    """Extract the score and reason from a judge response.

    Args:
        response: Raw judge completion.

    Returns:
        Score in JUDGE_SCORES and the reason, or None when the response holds no valid object.
    """
    start, end = response.find("{"), response.rfind("}")
    try:
        judgment = json.loads(response[start : end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None
    if not isinstance(judgment, dict):
        return None
    score = judgment.get("score")
    if isinstance(score, bool) or score not in JUDGE_SCORES:
        return None
    return float(score), str(judgment.get("reason", ""))


def pair_control_labels(items: list[EvaluationItem], seed: int) -> dict[str, str | None]:
    """Pair each item with another item of the same application for the floor control.

    The partner comes from a different trajectory of the same AgentNet domain and is drawn
    with a seeded generator in sample order, so the pairing is reproducible.

    Args:
        items: Evaluation items.
        seed: Seed of the draw.

    Returns:
        Sample identifiers mapped to the partner's label, or None when the domain has no other
        trajectory.
    """
    generator = random.Random(seed)
    partners = {}
    for item in sorted(items, key=lambda candidate: candidate.sample_id):
        candidates = [
            other
            for other in items
            if other.domain == item.domain and other.trajectory_id != item.trajectory_id
        ]
        partners[item.sample_id] = generator.choice(candidates).label if candidates else None
    return partners


async def judge_predictions(
    items: list[EvaluationItem],
    predictions: list[dict],
    judge_endpoint: ChatEndpoint,
    seed: int,
    writer: JsonlWriter,
    existing: list[dict],
) -> None:
    """Score every prediction and the two label controls against the teacher label.

    A prediction that is empty or stopped at the token limit is not sent to the judge and
    scores 0. A judge response without a valid score also scores 0 and is flagged. The judge
    sees only the label and one text, never the condition. The controls compare each label
    with itself and with the label of another trajectory of the same application.

    Args:
        items: Evaluation items.
        predictions: Prediction records.
        judge_endpoint: Endpoint of the judge.
        seed: Seed of the control pairing.
        writer: Destination of the judgment records.
        existing: Judgment records already written.
    """
    done = {(record["condition"], record["sample_id"]) for record in existing}
    labels = {item.sample_id: item.label for item in items}
    partners = pair_control_labels(items, seed)
    candidates = [
        (record["condition"], record["sample_id"], record["prediction"], record["finish_reason"])
        for record in predictions
    ]
    candidates += [("label_self", item.sample_id, item.label, "stop") for item in items]
    candidates += [
        ("label_other", sample_id, partner, "stop")
        for sample_id, partner in partners.items()
        if partner is not None
    ]

    async def judge(condition: str, sample_id: str, prediction: str, finish_reason: str) -> None:
        record = {"condition": condition, "sample_id": sample_id}
        is_prediction_failure = not prediction or finish_reason == "length"
        if is_prediction_failure:
            writer.append(
                record
                | {
                    "score": 0.0,
                    "reason": "Prediction failed or was truncated; not judged.",
                    "is_prediction_failure": True,
                    "is_judge_failure": False,
                    "judge_response": None,
                    "judge_call": None,
                }
            )
            return
        completion = await judge_endpoint.complete(
            build_judge_messages(labels[sample_id], prediction)
        )
        judgment = None if completion.is_truncated else parse_judgment(completion.text)
        score, reason = judgment if judgment is not None else (0.0, "")
        writer.append(
            record
            | {
                "score": score,
                "reason": reason,
                "is_prediction_failure": False,
                "is_judge_failure": judgment is None,
                "judge_response": completion.text,
                "judge_call": {
                    key: value for key, value in asdict(completion).items() if key != "text"
                },
            }
        )

    pending = [candidate for candidate in candidates if candidate[:2] not in done]
    logger.info("Requesting %d judgments", len(pending))
    await asyncio.gather(*(judge(*candidate) for candidate in pending))
