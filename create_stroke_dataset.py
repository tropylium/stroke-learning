import logging
from pathlib import Path

import hydra
from accelerate import Accelerator
from omegaconf import DictConfig

from src.strokes_v2 import (StrokeDataset, StrokeDatasetConfig,
                            load_autoencoder)
from src.strokes_v2 import \
    strokes as _register_strokes  # noqa: F401 — triggers @register decorators


@hydra.main(version_base=None, config_path="config", config_name="create_stroke_dataset")
def main(cfg: DictConfig) -> None:
    accelerator = Accelerator()

    if cfg.save_dir is None:
        save_dir = Path("strokes") / cfg.name.strip()
    else:
        save_dir = Path(cfg.save_dir)

    # Resolve stroke_names, optionally loading from a text file (one spec per
    # line). Supports generating a single dataset that aggregates many
    # distinct stroke specs as "config variants" — cheaper than spinning up
    # a separate VAE-loading run per spec.
    stroke_names = cfg.get("stroke_names")
    if stroke_names is not None:
        stroke_names = list(stroke_names)
    stroke_names_file = cfg.get("stroke_names_file")
    if stroke_names_file:
        if stroke_names:
            raise ValueError(
                "Set either stroke_names or stroke_names_file, not both."
            )
        stroke_names = [
            line.strip()
            for line in Path(stroke_names_file).read_text().splitlines()
            if line.strip()
        ]

    config = StrokeDatasetConfig(
        name=cfg.name,
        length=cfg.length,
        min_examples_per_variant=cfg.min_examples_per_variant,
        stroke_names=stroke_names,
        seed=cfg.seed,
        image_size=cfg.image_size,
        shard_size=cfg.shard_size,
    )

    if save_dir.exists() and not cfg.overwrite:
        raise ValueError(
            f"Dataset already exists at {save_dir}. "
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

    if accelerator.is_main_process:
        logger.info(
            f"Generating '{cfg.name}' stroke dataset "
            f"({config.num_variants} variants × {config.examples_per_variant} examples, "
            f"total {config.length}) across {accelerator.num_processes} process(es)..."
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        config.save(save_dir / StrokeDataset.CONFIG_FILE)

    accelerator.wait_for_everyone()

    device = accelerator.device
    logger.info(f"[rank {accelerator.process_index}] Loading VAE '{cfg.vae_model_id}' on {device}...")
    vae = load_autoencoder(cfg.vae_model_id, local_files_only=False).to(device)

    shard_indices = list(range(accelerator.process_index, config.num_shards, accelerator.num_processes))
    StrokeDataset.generate_and_save(
        config,
        save_dir,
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
