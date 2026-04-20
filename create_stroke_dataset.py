import logging
from pathlib import Path

import hydra
from accelerate import Accelerator
from omegaconf import DictConfig

from src.strokes_v2 import StrokeDataset, StrokeDatasetConfig, load_autoencoder
from src.strokes_v2 import (
    strokes as _register_strokes,
)  # noqa: F401 — triggers @register decorators
from src.strokes_v2.stroke_dataset import stroke_name_to_dir


@hydra.main(version_base=None, config_path="config", config_name="create_stroke_dataset")
def main(cfg: DictConfig) -> None:
    accelerator = Accelerator()

    # Derive save_dir from stroke_name when not explicitly set, using the
    # canonical "name,k=v,..." format so k=v pairs are encoded in the path.
    if cfg.save_dir is None:
        save_dir = Path("strokes") / stroke_name_to_dir(cfg.stroke_name)
    else:
        save_dir = Path(cfg.save_dir)

    config = StrokeDatasetConfig(
        save_dir=save_dir,
        stroke_name=cfg.stroke_name,
        length=cfg.length,
        seed=cfg.seed,
        image_size=cfg.image_size,
        shard_size=cfg.shard_size,
    )

    if config.save_dir.exists() and not cfg.overwrite:
        raise ValueError(
            f"Dataset already exists at {config.save_dir}. "
            f"Pass overwrite=true to regenerate."
        )

    logger = logging.getLogger()
    if accelerator.is_main_process:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.handlers.clear()
        logger.addHandler(handler)

    # Main process creates the output directory and saves the dataset config.
    if accelerator.is_main_process:
        logger.info(
            f"Generating '{config.stroke_name}' dataset ({config.length} samples) "
            f"across {accelerator.num_processes} process(es)..."
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        config.save(save_dir / StrokeDataset.CONFIG_FILE)

    accelerator.wait_for_everyone()

    # Each process loads the VAE on its own device and handles a disjoint shard subset.
    device = accelerator.device
    logger.info(f"[rank {accelerator.process_index}] Loading VAE '{cfg.vae_model_id}' on {device}...")
    # local_files_only=False to allow downloading on first run
    vae = load_autoencoder(cfg.vae_model_id, local_files_only=False).to(device)

    shard_indices = list(range(accelerator.process_index, config.num_shards, accelerator.num_processes))
    StrokeDataset.generate_and_save(
        config,
        logger,
        vae=vae,
        vae_device=device,
        reconstruct_error_threshold=cfg.reconstruct_error_threshold,
        shard_indices=shard_indices,
    )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info(f"Dataset saved to {save_dir}")


if __name__ == "__main__":
    main()
