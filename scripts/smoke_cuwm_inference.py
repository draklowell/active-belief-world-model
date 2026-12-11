import argparse
import logging
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image

from experiment_log import write_json
from training.manifest import load_manifest
from training.splits import order_deterministically
from world_models.config import build_cuwm, load_cuwm_config

logger = logging.getLogger(__name__)


def main() -> None:
    """Run one held-out transition through the configured CUWM serving APIs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Run a single CUWM serving sanity check.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.dataset_dir)
    validation = order_deterministically(
        manifest.filter(manifest["split"] == "validation"), 2026, 1
    )
    record = validation.row(0, named=True)
    config = load_cuwm_config(args.config)
    config.setdefault("prompt_set", "cuwm-qwen3vl")
    world_model = build_cuwm(config)
    image = (args.image_root / record["current_screenshot"]).read_bytes()
    prediction = world_model.predict(
        image, record["action"], gui_description=record["gui_description"]
    )
    with Image.open(BytesIO(prediction.predicted_screenshot)) as decoded:
        decoded.load()
        size = decoded.size
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "prediction.png").write_bytes(prediction.predicted_screenshot)
    write_json(
        args.output_dir / "prediction.json",
        {
            "sample_id": record["sample_id"],
            "action": record["action"],
            "source": record["current_screenshot"],
            "target": record["next_screenshot"],
            "reference": record["text_description"],
            "prediction": prediction.text_description,
            "image_size": size,
            "text_model": config["text_model"]["model"],
            "image_model": config["image_model"]["model"],
        },
    )
    logger.info("Saved the serving sanity check for %s", record["sample_id"])


if __name__ == "__main__":
    main()
