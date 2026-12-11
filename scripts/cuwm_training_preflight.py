import argparse
import json
import logging
import sys
from pathlib import Path

from experiment_log import write_json
from training.config import load_textual_config, load_visual_config
from training.runtime import check_persistent_storage, estimate_budget, require_cuda

logger = logging.getLogger(__name__)


def main() -> None:
    """Check the CUDA runtime or estimate compute units from a measured profile."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Preflight a CUWM run or estimate its cost.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("preflight")
    check.add_argument("stage", choices=("textual", "visual"))
    check.add_argument("--config", type=Path, required=True)
    check.add_argument("--output", type=Path)
    estimate = commands.add_parser("budget")
    estimate.add_argument("--profile", type=Path, required=True)
    estimate.add_argument("--steps", type=int, required=True)
    estimate.add_argument("--units-per-hour", type=float, required=True)
    estimate.add_argument("--overhead-seconds", type=float, default=0)
    estimate.add_argument("--reserve", type=float, default=0.25)
    args = parser.parse_args()
    if args.command == "budget":
        profile = json.loads(args.profile.read_text())
        seconds = profile.get("seconds_per_step")
        if seconds is None:
            parser.error("Profile has no measured optimizer steps after warmup.")
        report = estimate_budget(
            args.steps, seconds, args.overhead_seconds, args.units_per_hour, args.reserve
        )
    else:
        if args.stage == "textual":
            settings = load_textual_config(args.config)
            report = require_cuda(
                settings.runtime.precision,
                settings.model.attention_implementation,
                settings.model.quantization,
            )
        else:
            settings = load_visual_config(args.config)
            report = require_cuda(settings.runtime.precision)
        report["persistent_storage"] = check_persistent_storage(settings.output.persistent_dir)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, report)
    logger.info("%s", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
