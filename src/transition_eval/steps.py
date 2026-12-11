import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from agentnet import scan_jsonl
from cuwm_dataset import convert_code_to_tool_call

EXPORT_SPLITS = ("validation", "test")


def read_export_sample_ids(
    export_root: Path, splits: Iterable[str] = EXPORT_SPLITS
) -> pl.DataFrame:
    """Read the sample identities of the CUWM export splits from their textual label files.

    Args:
        export_root: Directory holding `text/<split>.jsonl` files of the CUWM export.
        splits: Split names to read.

    Returns:
        One row per sample with `split`, `trajectory_id`, `step_id` and the `image` name of the
        current screenshot in the export.
    """
    rows = []
    for split in splits:
        with (export_root / "text" / f"{split}.jsonl").open(encoding="utf-8") as labels_file:
            for line in labels_file:
                record = json.loads(line)
                trajectory_id, step_id = record["id"].split("/")
                rows.append(
                    {
                        "split": split,
                        "trajectory_id": trajectory_id,
                        "step_id": int(step_id),
                        "image": Path(record["image"]).name,
                    }
                )
    return pl.DataFrame(rows)


def load_trajectory_steps(trajectories: Path, trajectory_ids: Iterable[str]) -> pl.DataFrame:
    """Load the ordered AgentNet steps of trajectories with their converted tool calls.

    Args:
        trajectories: AgentNet JSON Lines file of trajectories.
        trajectory_ids: Trajectories to load.

    Returns:
        One row per step with `trajectory_id`, `domain`, `instruction`, `index`, `image`, the
        original `code`, the JSON `tool_call` serialized as the CUWM agent serializes it or null
        for unsupported code, and the AgentNet action text as `gui_description`.
    """
    steps = (
        scan_jsonl(trajectories)
        .filter(pl.col("task_id").is_in(list(trajectory_ids)))
        .select(pl.col("task_id").alias("trajectory_id"), "domain", "instruction", "traj")
        .explode("traj")
        .unnest("traj")
        .unnest("value")
        .select(
            "trajectory_id",
            "domain",
            "instruction",
            "index",
            "image",
            "code",
            pl.col("action").alias("gui_description"),
        )
        .sort("trajectory_id", "index")
        .collect()
    )
    tool_calls = [convert_code_to_tool_call(code) for code in steps["code"]]
    return steps.with_columns(
        pl.Series(
            "tool_call",
            [json.dumps(tool_call) if tool_call else None for tool_call in tool_calls],
            dtype=pl.String,
        )
    )


@dataclass(frozen=True)
class TrajectoryStep:
    """One AgentNet step as the replayed agent executed it.

    Attributes:
        position: Zero-based position of the step in its trajectory, which is the number of
            actions executed before it.
        index: AgentNet step index.
        image: File name of the screenshot on which the action was executed.
        tool_call: Executed action as the agent's tool call, or `{"code": ...}` holding the
            AgentNet code of an action the agent's action space cannot express.
        gui_description: AgentNet description of the action.
    """

    position: int
    index: int
    image: str
    tool_call: dict
    gui_description: str

    @property
    def is_supported(self) -> bool:
        """Whether the action is expressible in the agent's action space."""
        return "code" not in self.tool_call


@dataclass(frozen=True)
class EvaluationItem:
    """Test transition evaluated in every condition.

    Attributes:
        sample_id: Manifest sample identifier.
        trajectory_id: AgentNet trajectory identifier.
        step_id: AgentNet step index of the transition.
        position: Position of the step in its trajectory.
        domain: AgentNet application domain.
        instruction: AgentNet task instruction given to the belief tracker.
        current_screenshot: Manifest path of the current screenshot, relative to the image root.
        action: Executed tool call serialized as the CUWM agent serializes it.
        gui_description: AgentNet description of the action.
        label: Teacher label of the transition.
    """

    sample_id: str
    trajectory_id: str
    step_id: int
    position: int
    domain: str
    instruction: str
    current_screenshot: str
    action: str
    gui_description: str
    label: str


def build_trajectory_table(steps: pl.DataFrame) -> dict[str, list[TrajectoryStep]]:
    """Group loaded AgentNet steps into ordered trajectories of replayable steps.

    Args:
        steps: Output of load_trajectory_steps.

    Returns:
        Trajectory identifiers mapped to their steps in AgentNet order.
    """
    trajectories: dict[str, list[TrajectoryStep]] = {}
    for row in steps.iter_rows(named=True):
        trajectory = trajectories.setdefault(row["trajectory_id"], [])
        tool_call = json.loads(row["tool_call"]) if row["tool_call"] else {"code": row["code"]}
        trajectory.append(
            TrajectoryStep(
                len(trajectory), row["index"], row["image"], tool_call, row["gui_description"]
            )
        )
    return trajectories


def build_evaluation_items(
    samples: pl.DataFrame, steps: pl.DataFrame
) -> tuple[list[EvaluationItem], dict[str, list[TrajectoryStep]]]:
    """Attach AgentNet task context and trajectory history to selected manifest samples.

    Args:
        samples: Manifest samples chosen by `select_textual_split`.
        steps: AgentNet steps of the samples' trajectories from load_trajectory_steps.

    Returns:
        Evaluation items sorted by sample identifier, and the trajectories they belong to.
    """
    trajectories = build_trajectory_table(steps)
    context = steps.unique("trajectory_id").select("trajectory_id", "domain", "instruction")
    rows = samples.join(context, on="trajectory_id", how="left", validate="m:1")
    items = []
    for row in rows.sort("sample_id").iter_rows(named=True):
        positions = {step.index: step.position for step in trajectories[row["trajectory_id"]]}
        items.append(
            EvaluationItem(
                sample_id=row["sample_id"],
                trajectory_id=row["trajectory_id"],
                step_id=row["step_id"],
                position=positions[row["step_id"]],
                domain=row["domain"],
                instruction=row["instruction"],
                current_screenshot=row["current_screenshot"],
                action=row["action"],
                gui_description=row["gui_description"],
                label=row["text_description"].strip(),
            )
        )
    return items, trajectories


class FrameStore:
    """Reader of processed screenshots, the 1920x1088 frames the agent sends to Qwen3-VL.

    Args:
        image_root: Image root of the prepared dataset, holding processed frames under
            `text_images/`.
    """

    def __init__(self, image_root: Path) -> None:
        self.image_root = image_root

    def load(self, name: str) -> bytes:
        """Read the processed frame of an AgentNet screenshot.

        Args:
            name: AgentNet screenshot file name.

        Returns:
            PNG bytes of the processed frame.
        """
        return (self.image_root / "text_images" / name).read_bytes()

    def load_item_screenshot(self, item: EvaluationItem) -> bytes:
        """Read the current screenshot of an evaluation item from its manifest path.

        Args:
            item: Evaluation item.

        Returns:
            PNG bytes of the screenshot the textual stage receives.
        """
        return (self.image_root / item.current_screenshot).read_bytes()
