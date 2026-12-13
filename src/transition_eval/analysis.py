from dataclasses import asdict
from pathlib import Path

import plotly.express as px
import polars as pl

from experiment_log import write_json
from transition_eval.config import BASELINE_CONDITIONS, BELIEF_CONDITIONS, CONDITIONS
from transition_eval.evaluation import CONTROLS
from transition_eval.statistics import cluster_bootstrap_interval, exact_sign_test
from transition_eval.steps import EvaluationItem

PER_ITEM_FILE = "per_item.csv"
SUMMARY_FILE = "summary.json"
FIGURE_FILE = "paired_differences.html"


def build_per_item_table(
    items: list[EvaluationItem], predictions: list[dict], judgments: list[dict]
) -> pl.DataFrame:
    """Join items, predictions and judgments into one row per item and condition or control.

    Fails when a condition lacks a prediction or a judgment for any item, so an incomplete
    stage is never analyzed as if it were complete.

    Args:
        items: Evaluation items.
        predictions: Prediction records.
        judgments: Judgment records.

    Returns:
        Rows with item identity, step, domain, condition and its C-label, score, reason,
        failure flags, and prediction metadata, which is null for the controls.
    """
    item_table = pl.DataFrame([asdict(item) for item in items]).drop(
        "instruction", "current_screenshot", "action", "gui_description", "label"
    )
    prediction_table = pl.DataFrame(predictions, infer_schema_length=None).select(
        "condition",
        "sample_id",
        "history_steps",
        "belief_characters",
        "finish_reason",
        "prompt_tokens",
        "completion_tokens",
        "prediction",
    )
    judgment_table = pl.DataFrame(judgments).select(
        "condition", "sample_id", "score", "reason", "is_prediction_failure", "is_judge_failure"
    )
    expected = pl.DataFrame(
        {
            "condition": [condition for condition in CONDITIONS for _ in items],
            "sample_id": [item.sample_id for _ in CONDITIONS for item in items],
        }
    )
    for name, table in (("prediction", prediction_table), ("judgment", judgment_table)):
        missing = expected.join(table, on=["condition", "sample_id"], how="anti").height
        if missing:
            raise ValueError(f"{missing} item conditions have no {name}; finish that stage first.")
    return (
        judgment_table.join(item_table, on="sample_id", how="left")
        .join(prediction_table, on=["condition", "sample_id"], how="left")
        .with_columns(
            pl.col("condition")
            .replace_strict(CONDITIONS, default=pl.col("condition"))
            .alias("condition_id"),
            (pl.col("finish_reason") == "length").fill_null(False).alias("is_truncated"),
        )
        .sort("condition", "sample_id")
    )


def summarize_condition(rows: pl.DataFrame, resamples: int, seed: int) -> dict:
    """Summarize the scores and failures of one condition or control.

    Args:
        rows: Per-item rows of one condition.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        Score interval, failure counts and mean token and belief lengths.
    """
    return cluster_bootstrap_interval(
        rows["score"].to_numpy(), rows["trajectory_id"].to_numpy(), resamples, seed
    ) | {
        "prediction_failures": int(rows["is_prediction_failure"].sum()),
        "truncations": int(rows["is_truncated"].sum()),
        "judge_failures": int(rows["is_judge_failure"].sum()),
        "mean_prompt_tokens": rows["prompt_tokens"].mean(),
        "mean_completion_tokens": rows["completion_tokens"].mean(),
        "mean_belief_characters": rows["belief_characters"].mean(),
    }


def compare_conditions(
    table: pl.DataFrame, treatment: str, baseline: str, resamples: int, seed: int
) -> dict:
    """Compare two conditions on the same items with a clustered paired bootstrap and a sign test.

    Args:
        table: Per-item rows of the items to compare, in every condition.
        treatment: Condition whose score is the minuend.
        baseline: Condition whose score is the subtrahend.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        Mean paired difference with its interval, and the sign test of discordant items.
    """
    paired = (
        table.filter(pl.col("condition") == treatment)
        .select("sample_id", "trajectory_id", pl.col("score").alias("treatment"))
        .join(
            table.filter(pl.col("condition") == baseline).select(
                "sample_id", pl.col("score").alias("baseline")
            ),
            on="sample_id",
        )
    )
    differences = (paired["treatment"] - paired["baseline"]).to_numpy()
    return (
        {
            "treatment": treatment,
            "baseline": baseline,
            "comparison": f"{CONDITIONS[treatment]} - {CONDITIONS[baseline]}",
        }
        | cluster_bootstrap_interval(
            differences, paired["trajectory_id"].to_numpy(), resamples, seed
        )
        | exact_sign_test(differences)
    )


def summarize_tracker(beliefs: list[dict]) -> dict:
    """Summarize belief replay validity and belief length per tracker mode.

    Args:
        beliefs: Belief records from the replay stage.

    Returns:
        Per mode: number of beliefs, unparsed tracker responses, truncated tracker requests,
        unparsed verifications, truncated world-model predictions, history actions outside the
        agent's action space, and mean rendered characters and claims.
    """
    if not beliefs:
        return {}
    table = pl.DataFrame(
        [
            {
                "mode": record["mode"],
                "is_parsed": record["is_parsed"],
                "truncated_calls": sum(
                    call["finish_reason"] == "length" for call in record["calls"]
                ),
                "is_verification_failure": "verification_response" in record["trace"]
                and record["trace"]["verification"] is None,
                "is_prediction_truncated": (record["prediction_call"] or {}).get("finish_reason")
                == "length",
                "is_unsupported_action": record["is_supported_action"] is False,
                "rendered_characters": len(record["rendered_belief"]),
                "claims": len(record["belief"]["claims"]),
            }
            for record in beliefs
        ]
    )
    summary = table.group_by("mode").agg(
        pl.len().alias("beliefs"),
        (~pl.col("is_parsed")).sum().alias("unparsed_responses"),
        pl.col("truncated_calls").sum(),
        pl.col("is_verification_failure").sum().alias("verification_failures"),
        pl.col("is_prediction_truncated").sum().alias("truncated_predictions"),
        pl.col("is_unsupported_action").sum().alias("unsupported_actions"),
        pl.col("rendered_characters").mean().alias("mean_rendered_characters"),
        pl.col("claims").mean().alias("mean_claims"),
    )
    return {row.pop("mode"): row for row in summary.sort("mode").iter_rows(named=True)}


def plot_paired_differences(paired: list[dict], path: Path) -> None:
    """Plot the paired score differences of the belief conditions with their intervals.

    Args:
        paired: Comparisons from compare_conditions with a `subgroup` key.
        path: HTML file receiving the figure.
    """
    frame = pl.DataFrame(paired).with_columns(
        (pl.col("ci_high") - pl.col("mean")).alias("upper_error"),
        (pl.col("mean") - pl.col("ci_low")).alias("lower_error"),
    )
    figure = px.scatter(
        frame.to_pandas(),
        x="mean",
        y="comparison",
        color="subgroup",
        error_x="upper_error",
        error_x_minus="lower_error",
        title="Paired difference in main-change agreement with the teacher label (95% CI)",
        labels={
            "mean": "Mean score difference",
            "comparison": "Comparison",
            "subgroup": "Steps",
        },
    )
    figure.add_vline(x=0, line_dash="dash")
    figure.write_html(path)


def analyze_judgments(
    items: list[EvaluationItem],
    predictions: list[dict],
    judgments: list[dict],
    beliefs: list[dict],
    resamples: int,
    seed: int,
    late_step_threshold: int,
    output_dir: Path,
) -> dict:
    """Write the per-item table, the aggregate summary and the paired-difference figure.

    Every condition is summarized on all items and on the late-step subgroup. Each belief
    condition is compared with each baseline condition on the same items. Failed and truncated
    predictions are kept with score 0.

    Args:
        items: Evaluation items.
        predictions: Prediction records.
        judgments: Judgment records.
        beliefs: Belief records.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.
        late_step_threshold: Smallest step index of the late-step subgroup.
        output_dir: Directory receiving `per_item.csv`, `summary.json` and the figure.

    Returns:
        Summary written to `summary.json`.
    """
    table = build_per_item_table(items, predictions, judgments)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.write_csv(output_dir / PER_ITEM_FILE)
    subgroups = {
        "all": table,
        f"step >= {late_step_threshold}": table.filter(pl.col("step_id") >= late_step_threshold),
    }
    baseline_tokens = table.filter(pl.col("condition") == "no_history").select(
        "sample_id", pl.col("prompt_tokens").alias("baseline_prompt_tokens")
    )
    conditions = {}
    for condition in CONDITIONS:
        rows = table.filter(pl.col("condition") == condition)
        conditions[condition] = {"id": CONDITIONS[condition]} | {
            name: summarize_condition(
                subgroup.filter(pl.col("condition") == condition), resamples, seed
            )
            for name, subgroup in subgroups.items()
        }
        conditions[condition]["mean_added_prompt_tokens"] = (
            rows.join(baseline_tokens, on="sample_id")
            .select((pl.col("prompt_tokens") - pl.col("baseline_prompt_tokens")).mean())
            .item()
        )
    paired = [
        compare_conditions(subgroup, treatment, baseline, resamples, seed) | {"subgroup": name}
        for name, subgroup in subgroups.items()
        for treatment in BELIEF_CONDITIONS
        for baseline in BASELINE_CONDITIONS
    ]
    controls = {
        control: summarize_condition(table.filter(pl.col("condition") == control), resamples, seed)
        for control in CONTROLS
    }
    controls["label_other"]["unpaired_items"] = len(items) - controls["label_other"]["n"]
    summary = {
        "items": len(items),
        "trajectories": len({item.trajectory_id for item in items}),
        "late_step_items": subgroups[f"step >= {late_step_threshold}"]
        .filter(pl.col("condition") == "no_history")
        .height,
        "bootstrap": {"resamples": resamples, "seed": seed, "cluster": "trajectory_id"},
        "conditions": conditions,
        "paired_differences": paired,
        "controls": controls,
        "tracker": summarize_tracker(beliefs),
        "judge_requests": int(table["is_prediction_failure"].not_().sum()),
    }
    write_json(output_dir / SUMMARY_FILE, summary)
    plot_paired_differences(paired, output_dir / FIGURE_FILE)
    return summary
