from collections import Counter

import polars as pl

from agentnet import scan_jsonl
from training.actions import action_function_name, convert_agentnet_action
from training.config import CANONICAL_COLUMNS, AgentNetSource, ManifestSource
from training.manifest import (
    MANIFEST_SCHEMA,
    OPTIONAL_TEXT_COLUMNS,
    blank_to_null,
    canonicalize_records,
    read_records,
)


def build_agentnet_transitions(trajectories: pl.LazyFrame) -> pl.DataFrame:
    """Pair each AgentNet step with the screenshot of the following step of the same task.

    The screenshot of step t is taken before its action, so the action of step t leads to the
    screenshot of step t+1. The final step of a trajectory, usually `computer.terminate`, has
    no following observation and yields no transition, and neither does a step whose
    successor index is not t+1. The action is the executable `value.code` call and the GUI
    description is the natural-language `value.action`.

    Args:
        trajectories: AgentNet frame with one row per task and a `traj` list column.

    Returns:
        Frame with `trajectory_id`, `step_id`, `current_screenshot`, `action`,
        `gui_description`, and `next_screenshot`.
    """
    step = pl.col("traj")
    return (
        trajectories.select("task_id", "traj")
        .explode("traj")
        .select(
            pl.col("task_id").alias("trajectory_id"),
            step.struct.field("index").cast(pl.Int64).alias("step_id"),
            step.struct.field("image").alias("current_screenshot"),
            step.struct.field("value").struct.field("code").alias("action"),
            step.struct.field("value").struct.field("action").alias("gui_description"),
        )
        .sort("trajectory_id", "step_id")
        .with_columns(
            pl.col("current_screenshot").shift(-1).over("trajectory_id").alias("next_screenshot"),
            pl.col("step_id").shift(-1).over("trajectory_id").alias("next_step_id"),
        )
        .filter(pl.col("next_step_id") == pl.col("step_id") + 1)
        .drop("next_step_id")
        .collect()
    )


def convert_agentnet_actions(transitions: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Replace executable AgentNet actions with the tool calls the CUWM agent sends.

    Actions without a faithful agent equivalent become null, so validation rejects them as
    missing actions instead of training on an approximation.

    Args:
        transitions: AgentNet transitions with `value.code` in `action`.

    Returns:
        Transitions with tool-call actions, and the number of converted actions together
        with unconvertible actions counted by called function.
    """
    codes = transitions["action"].to_list()
    actions = [convert_agentnet_action(code) if code is not None else None for code in codes]
    unconvertible = Counter(
        action_function_name(code)
        for code, action in zip(codes, actions, strict=True)
        if code is not None and action is None
    )
    statistics = {
        "converted_actions": sum(action is not None for action in actions),
        "unconvertible_actions": dict(sorted(unconvertible.items())),
    }
    return transitions.with_columns(pl.Series("action", actions, pl.String)), statistics


def attach_labels(
    transitions: pl.DataFrame, labels: pl.DataFrame, columns: dict[str, str], join_on: list[str]
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Join transition labels from an independent annotation table.

    Label columns other than the join key replace the corresponding transition values where
    the label is not null. Transitions without a label keep null label columns, so unlabeled
    transitions are reported rather than fabricated.

    Args:
        transitions: Canonical transitions.
        labels: Annotation records in their source schema.
        columns: Canonical column names mapped to annotation column names; unmapped canonical
            columns are read under their own names when present.
        join_on: Canonical columns identifying a transition in both tables.

    Returns:
        Canonical transitions with labels, and counts of label records, label records whose
        key matches no transition, and label records sharing a key with another record.
    """
    sources = {name: columns.get(name, name) for name in CANONICAL_COLUMNS}
    available = [name for name in CANONICAL_COLUMNS if sources[name] in labels.columns]
    missing_keys = [name for name in join_on if name not in available]
    if missing_keys:
        raise ValueError(f"Label records lack join columns {missing_keys}.")
    renamed = labels.select(
        pl.col(sources[name]).cast(MANIFEST_SCHEMA[name], strict=False).alias(name)
        for name in available
    ).with_columns(blank_to_null(name) for name in OPTIONAL_TEXT_COLUMNS if name in available)
    label_columns = [name for name in available if name not in join_on]
    joined = transitions.join(
        renamed.rename({name: f"{name}_label" for name in label_columns}), on=join_on, how="left"
    ).with_columns(
        pl.coalesce(pl.col(f"{name}_label"), pl.col(name)).alias(name) for name in label_columns
    )
    statistics = {
        "label_records": renamed.height,
        "unmatched_labels": renamed.join(transitions, on=join_on, how="anti").height,
        "duplicate_label_keys": renamed.select(pl.struct(join_on).is_duplicated().sum()).item(),
    }
    return joined.select(CANONICAL_COLUMNS), statistics


def load_source_transitions(source: ManifestSource | AgentNetSource) -> tuple[pl.DataFrame, dict]:
    """Load canonical transitions using the configured source adapter.

    Args:
        source: Source adapter settings.

    Returns:
        Canonical transitions before validation, and adapter statistics such as record,
        step, transition, action conversion, and label counts.
    """
    if isinstance(source, ManifestSource):
        records = read_records(source.path)
        transitions = canonicalize_records(records, source.columns, source.source_name)
        return transitions, {"records": records.height}
    trajectories = scan_jsonl(source.trajectories)
    steps = trajectories.select(pl.col("traj").list.len().sum()).collect().item()
    pairs = build_agentnet_transitions(trajectories)
    statistics = {"steps": steps, "transitions": pairs.height}
    if source.action_format == "qwen3vl_tool_call":
        pairs, action_statistics = convert_agentnet_actions(pairs)
        statistics |= action_statistics
    transitions = canonicalize_records(pairs, {}, source.source_name)
    if source.labels is None:
        return transitions, statistics
    labeled, label_statistics = attach_labels(
        transitions, read_records(source.labels), source.label_columns, source.join_on
    )
    return labeled, statistics | label_statistics
