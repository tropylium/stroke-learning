import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.strokes_v2 import StrokeDataset, StrokeDatasetConfig
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401 — triggers @register decorators


@hydra.main(version_base=None, config_path="config", config_name="create_stroke_dataset")
def main(cfg: DictConfig) -> None:
    config = StrokeDatasetConfig(
        save_dir=Path(cfg.save_dir),
        stroke_name=cfg.stroke_name,
        length=cfg.length,
        seed=cfg.seed,
        image_size=cfg.image_size,
    )

    if config.save_dir.exists() and not cfg.overwrite:
        raise ValueError(
            f"Dataset already exists at {config.save_dir}. "
            f"Pass overwrite=true to regenerate."
        )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.handlers.clear()
    logger.addHandler(handler)

    logger.info(f"Generating '{config.stroke_name}' dataset ({config.length} samples)...")
    StrokeDataset.generate_and_save(config, logger)


if __name__ == "__main__":
    main()
