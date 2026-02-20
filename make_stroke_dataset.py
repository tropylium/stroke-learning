import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig
from pydantic import BaseModel

from src.dataset import StrokeDataset, StrokeDatasetConfig
from src.strokes import get_stroke


class MakeStrokeDatasetConfig(StrokeDatasetConfig):
    overwrite: bool = False

@hydra.main(version_base=None, config_path="config/dataset", config_name="stroke_dataset")
def main(raw_config: DictConfig) -> None:
    config = MakeStrokeDatasetConfig(
        save_dir=Path(raw_config.save_dir),
        stroke=get_stroke(raw_config.stroke),
        length=raw_config.length,
        seed=raw_config.seed,
        image_size=raw_config.image_size,
        image_type=raw_config.image_type,
        overwrite=raw_config.overwrite,
    )

    if config.save_dir.exists() and not config.overwrite:
        raise ValueError(f"Dataset already exists at {config.save_dir}")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.handlers.clear()
    logger.addHandler(console_handler)

    logger.info(f"Generating stroke dataset for {config.stroke.config.name} strokes...")

    StrokeDataset.generate_and_save(config, logger)

if __name__ == "__main__":
    main()