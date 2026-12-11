from pathlib import Path

from training.config import load_textual_config
from training.selection import select_textual_split
from training.splits import order_deterministically
from transition_eval.config import (
    BELIEF_CONDITIONS,
    CONDITIONS,
    TransitionEvalConfig,
)
from transition_eval.endpoint import ChatEndpoint, JsonlWriter, read_jsonl
from transition_eval.evaluation import (
    generate_predictions,
    index_beliefs,
    judge_predictions,
    pair_control_labels,
)
from transition_eval.replay import find_chain_targets, replay_beliefs
from transition_eval.steps import (
    EvaluationItem,
    FrameStore,
    TrajectoryStep,
    build_evaluation_items,
    load_trajectory_steps,
)

MODEL_STAGES = ("beliefs", "predict", "judge")
BELIEFS_FILE = "beliefs.jsonl"
PREDICTIONS_FILE = "predictions.jsonl"
JUDGMENTS_FILE = "judgments.jsonl"


def build_run_name(split: str, limit: int | None) -> str:
    """Name the default output directory of a split and an optional item limit.

    Args:
        split: Manifest split.
        limit: Number of evaluated items, or None for the whole split.

    Returns:
        Directory name such as `test` or `validation-20`.
    """
    return split if limit is None else f"{split}-{limit}"


def load_items(
    config: TransitionEvalConfig, split: str, limit: int | None
) -> tuple[list[EvaluationItem], dict[str, list[TrajectoryStep]], FrameStore, dict[str, int]]:
    """Select the evaluated transitions exactly as the textual training pipeline does.

    Args:
        config: Evaluation configuration.
        split: Manifest split.
        limit: Number of items kept in the seeded deterministic order, or all when None.

    Returns:
        Evaluation items, their trajectories, the frame reader and the selection counts.
    """
    textual_config = load_textual_config(config.textual_config)
    samples, counts = select_textual_split(textual_config, split)
    samples = order_deterministically(samples, config.seed, limit)
    steps = load_trajectory_steps(config.trajectories, samples["trajectory_id"].unique())
    items, trajectories = build_evaluation_items(samples, steps)
    return items, trajectories, FrameStore(textual_config.data.image_root), counts


def count_requests(
    config: TransitionEvalConfig,
    items: list[EvaluationItem],
    trajectories: dict[str, list[TrajectoryStep]],
) -> dict:
    """Count the requests and attached screenshots of every stage.

    Args:
        config: Evaluation configuration.
        items: Evaluation items.
        trajectories: Trajectory identifiers mapped to their steps.

    Returns:
        Request and screenshot counts per stage and tracker mode, with history statistics.
    """
    targets = find_chain_targets(items)
    chains, updates = len(targets), sum(targets.values())
    history = [
        step
        for trajectory_id, target in targets.items()
        for step in trajectories[trajectory_id][:target]
    ]
    paired_controls = sum(
        partner is not None for partner in pair_control_labels(items, config.seed).values()
    )
    raw_history_frames = sum(min(config.history_steps, item.position) for item in items)
    beliefs = {
        "freeform": {"requests": chains + updates, "screenshots": chains + 2 * updates},
        "structured": {"requests": chains + updates, "screenshots": chains + 2 * updates},
        "evu": {
            "tracker_requests": chains + 2 * updates,
            "world_model_requests": updates,
            "screenshots": chains + 5 * updates,
        },
    }
    return {
        "items": len(items),
        "trajectories": chains,
        "late_step_items": sum(item.step_id >= config.late_step_threshold for item in items),
        "replayed_actions": updates,
        "unsupported_history_actions": sum(not step.is_supported for step in history),
        "beliefs": beliefs,
        "predict": {
            "requests": len(CONDITIONS) * len(items),
            "screenshots": len(CONDITIONS) * len(items) + raw_history_frames,
        },
        "judge": {
            "condition_requests": len(CONDITIONS) * len(items),
            "control_requests": len(items) + paired_controls,
            "unpaired_label_other": len(items) - paired_controls,
        },
    }


async def run_stage(
    stage: str,
    config: TransitionEvalConfig,
    items: list[EvaluationItem],
    trajectories: dict[str, list[TrajectoryStep]],
    frames: FrameStore,
    run_dir: Path,
) -> None:
    """Run one model stage against its OpenAI-compatible endpoint, resuming its output.

    Args:
        stage: `beliefs`, `predict` or `judge`.
        config: Evaluation configuration.
        items: Evaluation items.
        trajectories: Trajectory identifiers mapped to their steps.
        frames: Reader of processed screenshots.
        run_dir: Directory holding the stage outputs.
    """
    if stage == "judge":
        await judge_predictions(
            items,
            read_jsonl(run_dir / PREDICTIONS_FILE),
            ChatEndpoint(config.judge_model, config.concurrency, config.seed),
            config.seed,
            JsonlWriter(run_dir / JUDGMENTS_FILE),
            read_jsonl(run_dir / JUDGMENTS_FILE),
        )
        return
    policy = ChatEndpoint(config.policy_model, config.concurrency, config.seed)
    if stage == "beliefs":
        await replay_beliefs(
            items,
            trajectories,
            frames,
            ChatEndpoint(config.belief_model, config.concurrency, config.seed),
            policy,
            BELIEF_CONDITIONS,
            config.concurrency,
            JsonlWriter(run_dir / BELIEFS_FILE),
            read_jsonl(run_dir / BELIEFS_FILE),
        )
        return
    await generate_predictions(
        items,
        trajectories,
        frames,
        index_beliefs(read_jsonl(run_dir / BELIEFS_FILE)),
        policy,
        config.history_steps,
        JsonlWriter(run_dir / PREDICTIONS_FILE),
        read_jsonl(run_dir / PREDICTIONS_FILE),
    )
