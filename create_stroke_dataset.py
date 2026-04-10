import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

HF_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub"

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

    from diffusers.models import AutoencoderKL

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading VAE '{cfg.vae_model_id}' on {device}...")
    vae = AutoencoderKL.from_pretrained(cfg.vae_model_id, cache_dir=HF_CACHE_DIR)
    vae.to(device).eval()

    StrokeDataset.generate_and_save(
        config,
        logger,
        vae=vae,
        vae_device=device,
        reconstruct_error_threshold=cfg.reconstruct_error_threshold,
    )


if __name__ == "__main__":
    main()
