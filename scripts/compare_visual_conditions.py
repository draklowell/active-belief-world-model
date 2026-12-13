import argparse
import json
import logging
import sys
from pathlib import Path

import polars as pl

from experiment_log import write_json
from transition_eval.statistics import cluster_bootstrap_interval, exact_sign_test

logger = logging.getLogger(__name__)

IDENTITY_CONDITION = "unedited_input"
METRICS = ("changed_mae", "psnr", "ssim", "mae", "unchanged_mae")
DECISION_METRIC = "changed_mae"
CONDITION_SETTINGS = ("condition", "adapter")
METRIC_LABELS = {
    "changed_mae": "changed MAE ↓",
    "psnr": "PSNR ↑",
    "ssim": "SSIM ↑",
    "mae": "MAE ↓",
    "unchanged_mae": "unchanged MAE ↓",
}


def read_samples(path: Path) -> list[dict]:
    """Read the per-item records of one visual evaluation.

    Args:
        path: `samples.jsonl` written by `evaluate_visual_model`.

    Returns:
        One record per rendered item.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pair_condition_records(conditions: dict[str, list[dict]]) -> pl.DataFrame:
    """Join rendered conditions on `sample_id` and add the unedited input as a condition.

    Every condition must cover the same items with the same seeds and identical unedited-input
    metrics, which shows that the same source and target crops were measured; otherwise a
    ValueError names the offending items.

    Args:
        conditions: Condition names mapped to their per-item records, reference first.

    Returns:
        Long frame with `condition`, `sample_id`, `trajectory_id`, `changed_fraction`, and one
        Float64 column per metric, where null marks an empty region.
    """
    reference_name, reference_records = next(iter(conditions.items()))
    reference = {record["sample_id"]: record for record in reference_records}
    for name, records in conditions.items():
        by_sample = {record["sample_id"]: record for record in records}
        if len(by_sample) != len(records) or by_sample.keys() != reference.keys():
            raise ValueError(f"{name} and {reference_name} cover different sample sets.")
        mismatched = sorted(
            sample_id
            for sample_id, record in by_sample.items()
            if record["seed"] != reference[sample_id]["seed"]
            or record["metrics"]["unchanged_input"]
            != reference[sample_id]["metrics"]["unchanged_input"]
        )
        if mismatched:
            raise ValueError(
                f"{name} differs from {reference_name} in seed or inputs: {mismatched}"
            )
    sources = [(name, "generated", records) for name, records in conditions.items()]
    sources.append((IDENTITY_CONDITION, "unchanged_input", reference_records))
    rows = [
        {
            "condition": name,
            "sample_id": record["sample_id"],
            "trajectory_id": record["trajectory_id"],
            "changed_fraction": record["metrics"]["changed_fraction"],
        }
        | {metric: record["metrics"][group][metric] for metric in METRICS}
        for name, group, records in sources
        for record in records
    ]
    return pl.DataFrame(
        rows,
        schema_overrides={metric: pl.Float64 for metric in METRICS},
        infer_schema_length=None,
    )


def summarize_conditions(table: pl.DataFrame, resamples: int, seed: int) -> list[dict]:
    """Estimate each condition's metric means with intervals clustered by trajectory.

    Items with an empty region or an infinite PSNR are left out of that metric only.

    Args:
        table: Long frame from pair_condition_records.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        One row per condition and metric with `n`, `clusters`, `mean`, `ci_low`, `ci_high`.
    """
    summaries = []
    for condition in table["condition"].unique(maintain_order=True):
        rows = table.filter(pl.col("condition") == condition)
        for metric in METRICS:
            valid = rows.filter(pl.col(metric).is_finite())
            interval = cluster_bootstrap_interval(
                valid[metric].to_numpy(), valid["trajectory_id"].to_numpy(), resamples, seed
            )
            summaries.append({"condition": condition, "metric": metric} | interval)
    return summaries


def compare_condition_pairs(
    table: pl.DataFrame, pairs: list[tuple[str, str]], resamples: int, seed: int
) -> list[dict]:
    """Compare conditions on the same items with a clustered paired bootstrap and a sign test.

    A difference is `treatment - baseline`; items where either value is null or infinite are
    left out of that metric.

    Args:
        table: Long frame from pair_condition_records.
        pairs: Treatment and baseline condition names.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        One row per pair and metric with the interval of the mean difference, the counts of
        positive, negative, and tied differences, and the sign-test `p_value`.
    """
    comparisons = []
    for treatment, baseline in pairs:
        paired = (
            table.filter(pl.col("condition") == treatment)
            .select("sample_id", "trajectory_id", *METRICS)
            .join(
                table.filter(pl.col("condition") == baseline).select("sample_id", *METRICS),
                on="sample_id",
                suffix="_baseline",
            )
        )
        for metric in METRICS:
            valid = paired.filter(
                pl.col(metric).is_finite() & pl.col(f"{metric}_baseline").is_finite()
            )
            differences = (valid[metric] - valid[f"{metric}_baseline"]).to_numpy()
            signs = exact_sign_test(differences)
            comparisons.append(
                {"treatment": treatment, "baseline": baseline, "metric": metric}
                | cluster_bootstrap_interval(
                    differences, valid["trajectory_id"].to_numpy(), resamples, seed
                )
                | signs
                | {"ties": differences.size - signs["positive"] - signs["negative"]}
            )
    return comparisons


def choose_world_model(comparisons: list[dict], reference: str) -> dict:
    """Apply the V1 rule: adopt a candidate only if its paired changed MAE is not worse.

    Among candidates whose mean paired difference to the reference is at most zero, the one
    with the lowest mean is chosen; otherwise the reference is kept.

    Args:
        comparisons: Rows from compare_condition_pairs.
        reference: Rendered condition every candidate is compared with.

    Returns:
        The rule, each candidate's paired statistic, and the chosen condition.
    """
    candidates = [
        row
        for row in comparisons
        if row["baseline"] == reference
        and row["metric"] == DECISION_METRIC
        and row["treatment"] != IDENTITY_CONDITION
    ]
    best = min(candidates, key=lambda row: row["mean"])
    chosen = best["treatment"] if best["mean"] <= 0 else reference
    return {
        "rule": f"choose a candidate only if mean paired {DECISION_METRIC} minus {reference} <= 0",
        "metric": DECISION_METRIC,
        "reference": reference,
        "candidates": [
            {
                key: row[key]
                for key in ("treatment", "n", "clusters", "mean", "ci_low", "ci_high", "p_value")
            }
            for row in candidates
        ],
        "chosen": chosen,
    }


def format_interval(row: dict) -> str:
    """Format a mean with its bootstrap interval and item count for a Markdown cell.

    Args:
        row: Interval mapping from cluster_bootstrap_interval.

    Returns:
        Text such as `0.1234 [0.1000, 0.1400] (n=317)`.
    """
    return f"{row['mean']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}] (n={row['n']})"


def render_tables(comparison: dict) -> str:
    """Render the condition means, paired differences, and decision as Markdown tables.

    Args:
        comparison: Result written to `comparison.json`.

    Returns:
        Markdown document with tables A, B, and C.
    """
    means = {(row["condition"], row["metric"]): row for row in comparison["condition_means"]}
    differences = {
        (row["treatment"], row["baseline"], row["metric"]): row
        for row in comparison["paired_differences"]
    }
    decision = comparison["decision"]
    fraction = comparison["changed_fraction"]
    lines = [
        f"# V1 visual conditions on the {comparison['evaluation']['split']} split",
        "",
        f"{comparison['item_count']} paired items from {comparison['trajectories']} "
        f"trajectories; 95 % cluster bootstrap intervals over trajectories, "
        f"{comparison['resamples']} resamples, seed {comparison['seed']}. Changed fraction: "
        f"min {fraction['min']:.4f}, median {fraction['median']:.4f}, "
        f"p95 {fraction['p95']:.4f}.",
        "",
        "## Table A: condition means",
        "",
        "| Condition | " + " | ".join(METRIC_LABELS[metric] for metric in METRICS) + " |",
        "| --- |" + " --- |" * len(METRICS),
    ]
    lines.extend(
        f"| {condition} | "
        + " | ".join(format_interval(means[condition, metric]) for metric in METRICS)
        + " |"
        for condition in comparison["conditions"]
    )
    lines.extend(
        [
            "",
            "## Table B: paired differences (treatment minus baseline)",
            "",
            "| Comparison | Δ changed MAE | lower / higher / tied | Sign-test p "
            "| Δ PSNR | Δ SSIM |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for treatment, baseline in comparison["pairs"]:
        changed = differences[treatment, baseline, DECISION_METRIC]
        lines.append(
            f"| {treatment} − {baseline} | {format_interval(changed)} | "
            f"{changed['negative']} / {changed['positive']} / {changed['ties']} | "
            f"{changed['p_value']:.4g} | "
            f"{format_interval(differences[treatment, baseline, 'psnr'])} | "
            f"{format_interval(differences[treatment, baseline, 'ssim'])} |"
        )
    lines.extend(
        [
            "",
            "## Table C: decision",
            "",
            f"Rule: {decision['rule']}.",
            "",
            "| Candidate | Mean Δ changed MAE | 95 % CI | n | Trajectories | Sign-test p |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    lines.extend(
        f"| {row['treatment']} | {row['mean']:.4f} | [{row['ci_low']:.4f}, {row['ci_high']:.4f}] "
        f"| {row['n']} | {row['clusters']} | {row['p_value']:.4g} |"
        for row in decision["candidates"]
    )
    lines.extend(["", f"Chosen image world model: **{decision['chosen']}**.", ""])
    return "\n".join(lines)


def compare_visual_conditions(sample_paths: dict[str, Path], resamples: int, seed: int) -> dict:
    """Compare rendered visual conditions and the unedited input on their shared items.

    Each `samples.jsonl` must sit beside the `evaluation.json` of its run, and the runs may
    differ only in condition and adapter; otherwise a ValueError names the differing runs.

    Args:
        sample_paths: Condition names mapped to their `samples.jsonl`, reference first.
        resamples: Number of bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        Inputs, shared evaluation settings, item and trajectory counts, changed-fraction
        distribution, condition means, paired differences, and the decision record.
    """
    settings = {
        name: json.loads((path.parent / "evaluation.json").read_text())
        for name, path in sample_paths.items()
    }
    shared = [
        {key: value for key, value in values.items() if key not in CONDITION_SETTINGS}
        for values in settings.values()
    ]
    if any(values != shared[0] for values in shared):
        raise ValueError(f"Visual evaluations differ beyond condition and adapter: {settings}")
    conditions = {name: read_samples(path) for name, path in sample_paths.items()}
    table = pair_condition_records(conditions)
    names = list(conditions)
    pairs = [(later, earlier) for i, earlier in enumerate(names) for later in names[i + 1 :]]
    pairs.extend((name, IDENTITY_CONDITION) for name in names)
    comparisons = compare_condition_pairs(table, pairs, resamples, seed)
    items = table.filter(pl.col("condition") == IDENTITY_CONDITION)
    fraction = items["changed_fraction"]
    return {
        "inputs": {name: str(path) for name, path in sample_paths.items()},
        "adapters": {name: values["adapter"] for name, values in settings.items()},
        "evaluation": shared[0],
        "conditions": [*names, IDENTITY_CONDITION],
        "pairs": pairs,
        "item_count": items.height,
        "trajectories": items["trajectory_id"].n_unique(),
        "resamples": resamples,
        "seed": seed,
        "changed_fraction": {
            "min": fraction.min(),
            "median": fraction.median(),
            "p95": fraction.quantile(0.95, interpolation="linear"),
        },
        "condition_means": summarize_conditions(table, resamples, seed),
        "paired_differences": comparisons,
        "decision": choose_world_model(comparisons, names[0]),
    }


def main() -> None:
    """Compare base and adapter renders of the visual test split and write the V1 decision."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Compare paired visual evaluation conditions.")
    parser.add_argument(
        "--condition",
        action="append",
        required=True,
        metavar="NAME=SAMPLES_JSONL",
        help="Rendered condition; repeat it, giving the reference condition first.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    sample_paths = {}
    for value in args.condition:
        name, separator, path = value.partition("=")
        if not separator or name in sample_paths or name == IDENTITY_CONDITION:
            parser.error(f"Invalid or repeated condition {value!r}.")
        sample_paths[name] = Path(path)
    if len(sample_paths) < 2:
        parser.error("Give at least two --condition values.")
    comparison = compare_visual_conditions(sample_paths, args.resamples, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "comparison.json", comparison)
    (args.output_dir / "comparison.md").write_text(render_tables(comparison))
    logger.info("Decision: %s", json.dumps(comparison["decision"]))


if __name__ == "__main__":
    main()
