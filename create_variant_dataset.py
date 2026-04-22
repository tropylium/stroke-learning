import logging
from pathlib import Path

import hydra
from accelerate import Accelerator
from omegaconf import DictConfig

from src.strokes_v2 import (VariantDataset, VariantDatasetConfig,
                            load_autoencoder)
from src.strokes_v2 import \
    strokes as _register_strokes  # noqa: F401 — triggers @register decorators


@hydra.main(version_base=None, config_path="config", config_name="create_variant_dataset")
def main(cfg: DictConfig) -> None:
    accelerator = Accelerator()

    if cfg.save_dir is None:
        save_dir = Path("variants") / cfg.pipeline_spec.strip()
    else:
        save_dir = Path(cfg.save_dir)

    config = VariantDatasetConfig(
        pipeline_spec=cfg.pipeline_spec,
        length=cfg.length,
        min_examples_per_variant=cfg.min_examples_per_variant,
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
            f"Generating '{cfg.pipeline_spec}' variant dataset "
            f"({config.num_variants} variants × {config.examples_per_variant} examples, "
            f"total {config.length}) across {accelerator.num_processes} process(es)..."
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        config.save(save_dir / VariantDataset.CONFIG_FILE)

    accelerator.wait_for_everyone()

    device = accelerator.device
    logger.info(f"[rank {accelerator.process_index}] Loading VAE '{cfg.vae_model_id}' on {device}...")
    vae = load_autoencoder(cfg.vae_model_id, local_files_only=False).to(device)

    shard_indices = list(range(accelerator.process_index, config.num_shards, accelerator.num_processes))
    VariantDataset.generate_and_save(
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
