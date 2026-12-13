import argparse
import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from transition_eval.analysis import SUMMARY_FILE, analyze_judgments
from transition_eval.config import load_transition_eval_config
from transition_eval.endpoint import read_jsonl
from transition_eval.sft_inputs import STRUCTURED_4096_FILE
from transition_eval.sft_runs import (
    ARM_NAMES,
    find_incomplete_stage,
    find_summary_differences,
    merge_structured_beliefs,
    prepare_run_dir,
    read_control_judgments,
    repair_jsonl,
)
from transition_eval.stages import (
    BELIEFS_FILE,
    JUDGMENTS_FILE,
    PREDICTIONS_FILE,
    build_run_name,
    count_requests,
    load_items,
)

logger = logging.getLogger(__name__)

ARM_CONFIG = "config/transition-quality-sft-{arm}.toml"


def locate_run_dirs(split: str) -> dict[str, Path]:
    """Find the run directory of every arm from its configuration.

    Args:
        split: Manifest split.

    Returns:
        Run directories by arm name.
    """
    return {
        arm: load_transition_eval_config(Path(ARM_CONFIG.format(arm=arm))).output_dir
        / build_run_name(split, None)
        for arm in ARM_NAMES
    }


def prepare(args: argparse.Namespace) -> None:
    """Create the arms' run directories and repair what an interrupted run left.

    Args:
        args: Parsed arguments.
    """
    controls = read_control_judgments(args.base_run_dir)
    with TemporaryDirectory() as scratch:
        merged = Path(scratch) / BELIEFS_FILE
        merge_structured_beliefs(args.base_run_dir / BELIEFS_FILE, args.structured_beliefs, merged)
        for arm, run_dir in locate_run_dirs(args.split).items():
            beliefs = merged if arm == "t2-4096" else args.base_run_dir / BELIEFS_FILE
            counts = prepare_run_dir(run_dir, beliefs, controls)
            torn = repair_jsonl(run_dir / PREDICTIONS_FILE)
            logger.info("Arm %s in %s: %s, torn predictions dropped %d", arm, run_dir, counts, torn)


def check(args: argparse.Namespace) -> None:
    """Exit with an error unless every arm holds exactly the records of a finished stage.

    Args:
        args: Parsed arguments.
    """
    config = load_transition_eval_config(Path(ARM_CONFIG.format(arm="t2")))
    items, trajectories, _, _ = load_items(config, args.split, None)
    requests = count_requests(config, items, trajectories)
    expected = {
        "predict": requests["predict"]["requests"],
        "judge": requests["judge"]["condition_requests"] + requests["judge"]["control_requests"],
    }[args.stage]
    problems = [
        problem
        for run_dir in locate_run_dirs(args.split).values()
        if (problem := find_incomplete_stage(run_dir, args.stage, expected))
    ]
    for problem in problems:
        logger.error("%s", problem)
    if problems:
        sys.exit(1)
    logger.info("Every arm holds the %d %s records.", expected, args.stage)


def verify_base(args: argparse.Namespace) -> None:
    """Rerun the analysis of the base run and compare it with the summary written by E1.

    Args:
        args: Parsed arguments.
    """
    config = load_transition_eval_config(Path(ARM_CONFIG.format(arm="t2")))
    items, _, _, _ = load_items(config, args.split, None)
    with TemporaryDirectory() as scratch:
        summary = analyze_judgments(
            items,
            read_jsonl(args.base_run_dir / PREDICTIONS_FILE),
            read_jsonl(args.base_run_dir / JUDGMENTS_FILE),
            read_jsonl(args.base_run_dir / BELIEFS_FILE),
            config.bootstrap_resamples,
            config.seed,
            config.late_step_threshold,
            Path(scratch),
        )
    reference = json.loads((args.base_run_dir / "analysis" / SUMMARY_FILE).read_text())
    differences = find_summary_differences(reference, json.loads(json.dumps(summary)))
    for difference in differences:
        logger.error("%s", difference)
    if differences:
        sys.exit(1)
    logger.info("The analysis of the base run reproduces E1's summary.")


def main() -> None:
    """Prepare, check and verify the run directories of the E1-SFT arms."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "verify-base"):
        command = commands.add_parser(name)
        command.add_argument("--split", default="test")
        command.add_argument(
            "--base-run-dir", type=Path, default=Path(".artifacts/transition-quality/test")
        )
    commands.choices["prepare"].add_argument(
        "--structured-beliefs", type=Path, default=STRUCTURED_4096_FILE
    )
    commands.choices["check"].add_argument("--stage", choices=["predict", "judge"], required=True)
    args = parser.parse_args()
    {"prepare": prepare, "check": check, "verify-base": verify_base}[args.command](args)


if __name__ == "__main__":
    main()
