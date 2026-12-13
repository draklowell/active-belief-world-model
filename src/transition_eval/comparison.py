from pathlib import Path

import polars as pl

from transition_eval.endpoint import read_jsonl
from transition_eval.stages import JUDGMENTS_FILE, PREDICTIONS_FILE
from transition_eval.statistics import cluster_bootstrap_interval, exact_sign_test

BASE_RUN = "e1"
CELLS = {
    "E1C0": (BASE_RUN, "no_history"),
    "E1C3": (BASE_RUN, "structured"),
    "E1C4": (BASE_RUN, "evu"),
    "A1": ("t1", "no_history"),
    "A2": ("t2", "no_history"),
    "A3": ("t2", "structured"),
    "A4": ("t2", "evu"),
    "A5": ("t2-4096", "structured"),
}
COMPARISONS = (
    ("A1", "E1C0"),
    ("A2", "E1C0"),
    ("A2", "A1"),
    ("A3", "A2"),
    ("A4", "A2"),
    ("A3", "E1C3"),
    ("A4", "E1C4"),
    ("A5", "A3"),
)
DESCRIPTIVE_COMPARISONS = (("A5", "A3"),)
CELL_COLUMNS = (
    "sample_id",
    "trajectory_id",
    "step_id",
    "score",
    "is_prediction_failure",
    "is_judge_failure",
    "is_truncated",
    "prompt_tokens",
    "completion_tokens",
)


def read_run_scores(run_dir: Path) -> pl.DataFrame:
    """Join the predictions and judgments of one run directory.

    Fails when a prediction has no judgment, so an unfinished stage is never compared.

    Args:
        run_dir: Run directory with `predictions.jsonl` and `judgments.jsonl`.

    Returns:
        One row per prediction with its condition, item, score and failure flags.
    """
    predictions = pl.DataFrame(read_jsonl(run_dir / PREDICTIONS_FILE), infer_schema_length=None)
    judgments = pl.DataFrame(read_jsonl(run_dir / JUDGMENTS_FILE), infer_schema_length=None)
    unjudged = predictions.join(judgments, on=["condition", "sample_id"], how="anti").height
    if unjudged:
        raise ValueError(f"{unjudged} predictions of {run_dir} have no judgment.")
    return (
        predictions.select(
            "condition",
            "sample_id",
            "trajectory_id",
            "step_id",
            "finish_reason",
            "prompt_tokens",
            "completion_tokens",
        )
        .join(
            judgments.select(
                "condition", "sample_id", "score", "is_prediction_failure", "is_judge_failure"
            ),
            on=["condition", "sample_id"],
            validate="1:1",
        )
        .with_columns((pl.col("finish_reason") == "length").alias("is_truncated"))
    )


def select_cell(runs: dict[str, pl.DataFrame], cell: str) -> pl.DataFrame:
    """Select the rows of one reported cell.

    Args:
        runs: Scores of each run directory by run name.
        cell: Cell name from CELLS.

    Returns:
        The cell's rows, one per item, with the columns in CELL_COLUMNS.
    """
    run, condition = CELLS[cell]
    return runs[run].filter(pl.col("condition") == condition).select(CELL_COLUMNS)


def compare_cells(
    treatment: pl.DataFrame,
    baseline: pl.DataFrame,
    names: tuple[str, str],
    resamples: int,
    seed: int,
) -> dict:
    """Compare two cells item by item with a clustered paired bootstrap and a sign test.

    Args:
        treatment: Rows of the cell whose score is the minuend.
        baseline: Rows of the cell whose score is the subtrahend.
        names: Names of the treatment and baseline cells.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        Mean paired difference with its trajectory-clustered interval, the cell means, and the
        sign test of the discordant items.
    """
    paired = treatment.select(
        "sample_id", "trajectory_id", pl.col("score").alias("treatment")
    ).join(
        baseline.select("sample_id", pl.col("score").alias("baseline")),
        on="sample_id",
        validate="1:1",
    )
    if paired.height != treatment.height or paired.height != baseline.height:
        raise ValueError(f"{names[0]} and {names[1]} do not cover the same items.")
    differences = (paired["treatment"] - paired["baseline"]).to_numpy()
    return (
        {
            "comparison": f"{names[0]} - {names[1]}",
            "treatment_mean": float(paired["treatment"].to_numpy().mean()),
            "baseline_mean": float(paired["baseline"].to_numpy().mean()),
        }
        | cluster_bootstrap_interval(
            differences, paired["trajectory_id"].to_numpy(), resamples, seed
        )
        | exact_sign_test(differences)
    )


def compare_runs(
    runs: dict[str, pl.DataFrame], resamples: int, seed: int, late_step_threshold: int
) -> list[dict]:
    """Run every comparison whose two cells are available, on all items and on late steps.

    Args:
        runs: Scores of each run directory by run name, the base run under BASE_RUN.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.
        late_step_threshold: Smallest step index of the late-step subgroup.

    Returns:
        One record per comparison and subgroup.
    """
    rows = []
    for treatment, baseline in COMPARISONS:
        if any(CELLS[cell][0] not in runs for cell in (treatment, baseline)):
            continue
        cells = (select_cell(runs, treatment), select_cell(runs, baseline))
        for subgroup, is_late in (("all", False), (f"step >= {late_step_threshold}", True)):
            parts = [
                cell.filter(pl.col("step_id") >= late_step_threshold) if is_late else cell
                for cell in cells
            ]
            rows.append(
                compare_cells(parts[0], parts[1], (treatment, baseline), resamples, seed)
                | {
                    "subgroup": subgroup,
                    "is_descriptive_only": (treatment, baseline) in DESCRIPTIVE_COMPARISONS,
                }
            )
    return rows


def summarize_cells(
    runs: dict[str, pl.DataFrame], resamples: int, seed: int, late_step_threshold: int
) -> list[dict]:
    """Summarize every available cell's score, failures and token counts.

    Args:
        runs: Scores of each run directory by run name.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.
        late_step_threshold: Smallest step index of the late-step subgroup.

    Returns:
        One record per cell and subgroup with the mean score and its clustered interval.
    """
    rows = []
    for cell, (run, _) in CELLS.items():
        if run not in runs:
            continue
        rows_of_cell = select_cell(runs, cell)
        for subgroup, part in (
            ("all", rows_of_cell),
            (
                f"step >= {late_step_threshold}",
                rows_of_cell.filter(pl.col("step_id") >= late_step_threshold),
            ),
        ):
            rows.append(
                {"cell": cell, "run": run, "condition": CELLS[cell][1], "subgroup": subgroup}
                | cluster_bootstrap_interval(
                    part["score"].to_numpy(), part["trajectory_id"].to_numpy(), resamples, seed
                )
                | {
                    "prediction_failures": int(part["is_prediction_failure"].sum()),
                    "truncations": int(part["is_truncated"].sum()),
                    "judge_failures": int(part["is_judge_failure"].sum()),
                    "mean_prompt_tokens": part["prompt_tokens"].mean(),
                    "mean_completion_tokens": part["completion_tokens"].mean(),
                }
            )
    return rows
