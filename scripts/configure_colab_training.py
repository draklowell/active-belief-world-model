import argparse
import logging
import sys
import tomllib
from pathlib import Path

import tomli_w

from training.config import TextualTrainingConfig, VisualTrainingConfig
from training.data_archive import BUNDLE_FILE, read_bundle

logger = logging.getLogger(__name__)


def main() -> None:
    """Resolve a Colab run configuration with local data and persistent output paths."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Resolve a CUWM training config for Colab.")
    parser.add_argument("stage", choices=("textual", "visual"))
    parser.add_argument("--template", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--persistent", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--minutes", type=float)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--units-per-hour", type=float)
    parser.add_argument("--visual-max-size", type=int)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--belief-export", type=Path)
    args = parser.parse_args()
    source = args.template or Path(f"config/training/{args.stage}.toml")
    data = tomllib.loads(source.read_text())
    variant = "text" if args.stage == "textual" else "edit"
    data["data"]["dataset_dir"] = str(args.dataset / "data/processed" / f"cuwm_export_{variant}")
    data["data"]["image_root"] = str(args.dataset / "data/raw/cuwm")
    with (args.dataset / BUNDLE_FILE).open("rb") as bundle:
        data["data"]["dataset_version"] = read_bundle(bundle)["version"]
    data["output"].update(
        output_dir=str(args.runs),
        persistent_dir=str(args.persistent),
        run_name=args.run_name,
    )
    if args.max_steps is not None:
        data["optimization"]["max_steps"] = args.max_steps
    if args.epochs is not None:
        data["optimization"]["epochs"] = args.epochs
    if args.minutes is not None:
        data["runtime"]["max_runtime_seconds"] = args.minutes * 60
    if args.save_steps is not None:
        data["output"]["save_steps"] = args.save_steps
    if args.units_per_hour is not None:
        data["runtime"]["colab_units_per_hour"] = args.units_per_hour
    if args.precision is not None:
        data["runtime"]["precision"] = args.precision
    if args.stage == "textual" and args.belief_export is not None:
        data.setdefault("belief", {})["export_path"] = str(args.belief_export)
    if args.stage == "visual" and args.visual_max_size is not None:
        data["model"]["max_size"] = args.visual_max_size
    model = TextualTrainingConfig if args.stage == "textual" else VisualTrainingConfig
    validated = model.model_validate(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        tomli_w.dumps(validated.model_dump(mode="json", exclude_none=True)), encoding="utf-8"
    )
    logger.info("Wrote resolved configuration to %s", args.output)


if __name__ == "__main__":
    main()
