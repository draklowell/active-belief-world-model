import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from transition_eval.comparison import (
    CELLS,
    COMPARISONS,
    compare_cells,
    compare_runs,
    read_run_scores,
    summarize_cells,
)
from transition_eval.statistics import cluster_bootstrap_interval, exact_sign_test

TRAJECTORIES = ("a", "a", "b", "b", "c", "c", "d", "d")
CONDITION_NAMES = ("no_history", "structured", "evu")


def build_run(scores: dict[str, list[float]], order: list[int] | None = None) -> pl.DataFrame:
    indexes = order or list(range(len(TRAJECTORIES)))
    return pl.DataFrame(
        [
            {
                "condition": condition,
                "sample_id": f"{TRAJECTORIES[index]}/{index}",
                "trajectory_id": TRAJECTORIES[index],
                "step_id": index % 4,
                "score": values[index],
                "is_prediction_failure": False,
                "is_judge_failure": False,
                "is_truncated": False,
                "prompt_tokens": 100,
                "completion_tokens": 10,
            }
            for condition, values in scores.items()
            for index in indexes
        ]
    )


def constant(value: float) -> list[float]:
    return [value] * len(TRAJECTORIES)


def test_comparison_pairs_items_by_sample_id_not_by_row_order() -> None:
    values = [1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 0.5, 0.0]
    treatment = build_run({"no_history": values}, order=[7, 6, 5, 4, 3, 2, 1, 0])
    baseline = build_run({"no_history": constant(0.5)})

    result = compare_cells(
        treatment.filter(pl.col("condition") == "no_history"),
        baseline.filter(pl.col("condition") == "no_history"),
        ("A1", "E1C0"),
        resamples=500,
        seed=2026,
    )

    differences = np.array(values) - 0.5
    expected = cluster_bootstrap_interval(differences, np.array(TRAJECTORIES), 500, 2026)
    assert result["comparison"] == "A1 - E1C0"
    assert result["mean"] == pytest.approx(differences.mean())
    assert result["ci_low"] == expected["ci_low"]
    assert result["ci_high"] == expected["ci_high"]
    assert result["clusters"] == 4
    assert (result["positive"], result["negative"]) == (
        exact_sign_test(differences)["positive"],
        exact_sign_test(differences)["negative"],
    )
    assert result["p_value"] == exact_sign_test(differences)["p_value"]
    assert result["treatment_mean"] == pytest.approx(np.mean(values))


def test_comparison_rejects_cells_that_cover_different_items() -> None:
    treatment = build_run({"no_history": constant(1.0)})
    baseline = build_run({"no_history": constant(0.0)}, order=[0, 1, 2, 3, 4, 5, 6])

    with pytest.raises(ValueError, match="same items"):
        compare_cells(treatment, baseline, ("A1", "E1C0"), 10, 2026)


def test_compare_runs_runs_every_planned_pair_on_all_items_and_late_steps() -> None:
    runs = {
        "e1": build_run(
            {"no_history": constant(0.0), "structured": constant(0.0), "evu": constant(0.0)}
        ),
        "t1": build_run({"no_history": constant(1.0)}),
        "t2": build_run(
            {"no_history": constant(1.0), "structured": constant(0.5), "evu": constant(0.5)}
        ),
        "t2-4096": build_run({"structured": constant(1.0)}),
    }

    rows = compare_runs(runs, resamples=50, seed=2026, late_step_threshold=3)

    assert [(row["comparison"], row["subgroup"]) for row in rows] == [
        (f"{treatment} - {baseline}", subgroup)
        for treatment, baseline in COMPARISONS
        for subgroup in ("all", "step >= 3")
    ]
    by_name = {(row["comparison"], row["subgroup"]): row for row in rows}
    assert by_name["A1 - E1C0", "all"]["mean"] == 1.0
    assert by_name["A1 - E1C0", "all"]["n"] == 8
    assert by_name["A1 - E1C0", "step >= 3"]["n"] == 2
    assert by_name["A3 - A2", "all"]["mean"] == -0.5
    assert by_name["A5 - A3", "all"]["is_descriptive_only"] is True
    assert by_name["A2 - A1", "all"]["is_descriptive_only"] is False
    assert by_name["A2 - A1", "all"]["p_value"] == 1.0


def test_compare_runs_skips_pairs_whose_run_is_missing() -> None:
    runs = {
        "e1": build_run({"no_history": constant(0.0)}),
        "t1": build_run({"no_history": constant(1.0)}),
    }

    rows = compare_runs(runs, 50, 2026, 3)

    assert {row["comparison"] for row in rows} == {"A1 - E1C0"}


def test_summaries_cover_each_available_cell_and_failure_count() -> None:
    runs = {
        "e1": build_run(
            {"no_history": constant(0.5), "structured": constant(1.0), "evu": constant(0.0)}
        )
    }

    cells = summarize_cells(runs, 50, 2026, 3)

    assert {(row["cell"], row["subgroup"]) for row in cells} == {
        (cell, subgroup) for cell in ("E1C0", "E1C3", "E1C4") for subgroup in ("all", "step >= 3")
    }
    assert {row["cell"]: row["mean"] for row in cells if row["subgroup"] == "all"} == {
        "E1C0": 0.5,
        "E1C3": 1.0,
        "E1C4": 0.0,
    }
    assert all(row["truncations"] == 0 for row in cells)
    assert set(CELLS) >= {row["cell"] for row in cells}


def write_records(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_read_run_scores_joins_judgments_and_flags_truncation(tmp_path: Path) -> None:
    prediction = {
        "condition": "no_history",
        "sample_id": "a/0",
        "trajectory_id": "a",
        "step_id": 0,
        "finish_reason": "length",
        "prompt_tokens": 5,
        "completion_tokens": 7,
    }
    judgment = {
        "condition": "no_history",
        "sample_id": "a/0",
        "score": 0.0,
        "is_prediction_failure": True,
        "is_judge_failure": False,
    }
    write_records(tmp_path / "predictions.jsonl", [prediction])
    write_records(tmp_path / "judgments.jsonl", [judgment, judgment | {"condition": "label_self"}])

    scores = read_run_scores(tmp_path)

    assert scores.height == 1
    assert scores["is_truncated"].to_list() == [True]
    write_records(tmp_path / "judgments.jsonl", [judgment | {"condition": "label_self"}])
    with pytest.raises(ValueError, match="no judgment"):
        read_run_scores(tmp_path)
