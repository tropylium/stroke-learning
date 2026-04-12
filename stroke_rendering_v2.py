import logging
from datetime import datetime
from pathlib import Path
from typing import Literal

import hydra
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, model_validator
from torch.utils.data import DataLoader, Subset

import wandb
from src.stroke_rendering_v2.setup import (
    evaluate,
    get_loss_fn,
    load_checkpoint,
    save_checkpoint,
    setup_augment,
    setup_dataset,
    setup_models,
    train_epoch,
)
from src.strokes_v2 import load_autoencoder
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401


class TrainingConfig(BaseModel):
    model_config = {"extra": "ignore"}

    epochs: int
    batch_size: int
    learning_rate: float
    train_size: int
    test_size: int
    loss: str = "mse"
    scheduler: Literal["constant", "cosine"] = "constant"
    weight_decay: float = 1e-3


class WandbConfig(BaseModel):
    model_config = {"extra": "ignore"}

    disabled: bool = False
    project: str
    entity: str | None = None
    name: str | None = None
    notes: str | None = None
    tags: list[str] = []
    log_interval: int = 1
    test_interval: int = 20
    vis_batch_size: int = 8


class StrokeRenderingV2Config(BaseModel):
    model_config = {"extra": "ignore"}

    name: str = ""
    stroke_name: str
    # Populated after loading the dataset; takes precedence over stroke_name
    # when resolving the dataset directory (e.g. when reloading a saved run config).
    stroke_dataset: dict | None = None
    stroke_embedder: dict
    stroke_renderer: dict
    training: TrainingConfig
    wandb: WandbConfig
    # "pixel": renderer predicts RGBA images directly (original regime).
    # "latent": renderer predicts VAE latents; requires a dataset with pre-encoded
    #           latents (created by create_stroke_dataset.py). The VAE is loaded
    #           for evaluation visualisation only — not used during training.
    output_space: Literal["pixel", "latent"] = "pixel"
    vae_model_id: str = "stabilityai/sd-vae-ft-mse"

    @model_validator(mode="after")
    def _validate_output_space(self):
        renderer_type = self.stroke_renderer.get("type", "")
        if self.output_space == "latent" and renderer_type == "naive_cnn":
            raise ValueError(
                "stroke_renderer='naive_cnn' is not compatible with output_space='latent'. "
                "Use stroke_renderer=latent_cnn instead."
            )
        if self.output_space == "pixel" and renderer_type == "latent_cnn":
            raise ValueError(
                "stroke_renderer='latent_cnn' is not compatible with output_space='pixel'. "
                "Use stroke_renderer=naive_cnn instead."
            )
        if self.output_space == "latent" and self.training.loss != "mse":
            raise ValueError(
                f"loss='{self.training.loss}' is not compatible with output_space='latent' — "
                "latent channels have no spatial/alpha semantics. Use loss='mse'."
            )
        return self


def _setup_run_dir(name: str) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d--%H-%M-%S")
    label = name if name else "untitled"
    run_dir = Path("runs") / "stroke_rendering" / f"{timestamp}_{label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _setup_logging(run_dir: Path) -> None:
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(run_dir / "training.log")
    fh.setFormatter(formatter)
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)


@hydra.main(version_base=None, config_path="config", config_name="stroke_rendering_v2")
def main(hydra_cfg: DictConfig) -> None:
    # Parse OmegaConf → Pydantic at the boundary; all downstream code uses cfg.
    cfg = StrokeRenderingV2Config(**OmegaConf.to_container(hydra_cfg, resolve=True))

    run_dir = _setup_run_dir(cfg.name)
    _setup_logging(run_dir)
    logger = logging.getLogger(__name__)
    logger.info(f"Run directory: {run_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load dataset — mode is derived from output_space (latent → only latents, pixel → only images)
    full_dataset = setup_dataset(
        cfg.stroke_dataset, cfg.stroke_name, logger, device=device,
        output_space=cfg.output_space,
    )

    # Enrich config with full stroke dataset metadata for reproducibility
    cfg = cfg.model_copy(update={"stroke_dataset": full_dataset.config.to_dict()})

    # Train / test split
    train_dataset = Subset(full_dataset, range(cfg.training.train_size))
    test_dataset = Subset(
        full_dataset,
        range(cfg.training.train_size, cfg.training.train_size + cfg.training.test_size),
    )
    train_loader = DataLoader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=cfg.training.batch_size)

    logger.info(
        f"Dataset: {full_dataset.config.length} samples | "
        f"train={cfg.training.train_size}, test={cfg.training.test_size} | "
        f"output_space={cfg.output_space}"
    )

    # Build models
    embedder, renderer = setup_models(
        cfg.stroke_embedder, cfg.stroke_renderer, full_dataset, logger,
        output_space=cfg.output_space,
    )
    augment = setup_augment(embedder, logger)
    embedder = embedder.to(device)
    renderer = renderer.to(device)

    # Load VAE for latent decoding (visualisation only — not used during training)
    vae = None
    if cfg.output_space == "latent":
        logger.info(f"Loading VAE '{cfg.vae_model_id}' for visualisation decoding...")
        vae = load_autoencoder(cfg.vae_model_id).to(device)
        logger.info("VAE loaded.")

    optimizer = torch.optim.AdamW(
        list(embedder.parameters()) + list(renderer.parameters()),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    if cfg.training.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.training.epochs
        )
    else:
        scheduler = None
    logger.info(f"LR scheduler: {cfg.training.scheduler}")

    # Save config (before training so it's always present even on crash)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg.model_dump(), f)
    logger.info(f"Config saved to {run_dir / 'config.yaml'}")

    # WandB init
    if cfg.wandb.disabled:
        wandb.init(mode="disabled")
        logger.info("WandB disabled")
    else:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.name or cfg.name,
            notes=cfg.wandb.notes,
            tags=cfg.wandb.tags,
            config=cfg.model_dump(),
        )
        wandb.log(
            {
                "model/embedder_params": sum(p.numel() for p in embedder.parameters()),
                "model/renderer_params": sum(p.numel() for p in renderer.parameters()),
            },
            step=0,
        )

    loss_fn = get_loss_fn(cfg.training.loss)
    logger.info(f"Loss function: {cfg.training.loss}")

    # Training loop
    logger.info(f"Training for {cfg.training.epochs} epochs...")
    for epoch in range(cfg.training.epochs + 1):
        if epoch % cfg.wandb.test_interval == 0:
            test_loss, vis_grid = evaluate(
                embedder,
                renderer,
                test_loader,
                device,
                vis_batch_size=cfg.wandb.vis_batch_size,
                loss_fn=loss_fn,
                output_space=cfg.output_space,
                vae=vae,
                augment=augment,
            )
            log = {"test_loss": test_loss}
            if vis_grid is not None:
                log["vis/target_vs_pred"] = vis_grid
            wandb.log(log, step=epoch)
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | test_loss={test_loss:.6f}"
            )
        if epoch >= cfg.training.epochs:
            break
        train_loss = train_epoch(
            embedder,
            renderer,
            train_loader,
            optimizer,
            device,
            loss_fn=loss_fn,
            output_space=cfg.output_space,
            augment=augment,
        )
        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = cfg.training.learning_rate

        if epoch % cfg.wandb.log_interval == 0:
            wandb.log({"train_loss": train_loss, "lr": current_lr}, step=epoch)
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"train_loss={train_loss:.6f} | lr={current_lr:.2e}"
            )

    # Final evaluation and save
    final_test_loss = evaluate(
        embedder,
        renderer,
        test_loader,
        device,
        loss_fn=loss_fn,
        output_space=cfg.output_space,
        augment=augment,
    )
    wandb.log({"final_test_loss": final_test_loss}, step=cfg.training.epochs)
    logger.info(f"Final test loss: {final_test_loss:.6f}")

    save_checkpoint(
        run_dir, embedder, renderer, cfg.model_dump(),
        epoch=cfg.training.epochs,
        test_loss=final_test_loss,
        name="final",
    )
    logger.info(f"Models saved to {run_dir}/final_{{embedder,renderer}}.pt")

    wandb.finish()
    logger.info(f"Done. All outputs at: {run_dir}")


if __name__ == "__main__":
    main()
