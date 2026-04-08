import logging
from datetime import datetime
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset

import wandb
from src.stroke_rendering_v2.setup import (evaluate, get_loss_fn,
                                           load_checkpoint, save_checkpoint,
                                           setup_dataset, setup_models,
                                           train_epoch)
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401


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
def main(config: DictConfig) -> None:
    run_dir = _setup_run_dir(config.get("name", ""))
    _setup_logging(run_dir)
    logger = logging.getLogger(__name__)
    logger.info(f"Run directory: {run_dir}")

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load dataset
    full_dataset = setup_dataset(config, logger, device=device)

    # Enrich config with full stroke dataset metadata for reproducibility
    config_dict = OmegaConf.to_container(config, resolve=True)
    config_dict["stroke_dataset"] = full_dataset.config.to_dict()
    config = OmegaConf.create(config_dict)

    # Train / test split
    train_dataset = Subset(full_dataset, range(config.training.train_size))
    test_dataset = Subset(
        full_dataset,
        range(config.training.train_size, config.training.train_size + config.training.test_size),
    )
    train_loader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.training.batch_size)

    logger.info(
        f"Dataset: {full_dataset.config.length} samples | "
        f"train={config.training.train_size}, test={config.training.test_size}"
    )

    # Build models
    embedder, renderer = setup_models(config, full_dataset, logger)
    embedder = embedder.to(device)
    renderer = renderer.to(device)

    # Optimizer + cosine annealing scheduler
    optimizer = torch.optim.Adam(
        list(embedder.parameters()) + list(renderer.parameters()),
        lr=config.training.learning_rate,
    )
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer, T_max=config.training.epochs
    # )

    # Save config (before training so it's always present even on crash)
    OmegaConf.save(config, run_dir / "config.yaml")
    logger.info(f"Config saved to {run_dir / 'config.yaml'}")

    # WandB init
    wandb_disabled = config.wandb.get("disabled", False)
    if wandb_disabled:
        wandb.init(mode="disabled")
        logger.info("WandB disabled")
    else:
        wandb_name = config.wandb.name or config.get("name", None) or None
        wandb.init(
            project=config.wandb.project,
            entity=config.wandb.entity,
            name=wandb_name,
            tags=list(config.wandb.tags),
            config=OmegaConf.to_container(config, resolve=True),
        )
        wandb.log(
            {
                "model/embedder_params": sum(p.numel() for p in embedder.parameters()),
                "model/renderer_params": sum(p.numel() for p in renderer.parameters()),
            },
            step=0,
        )

    loss_fn = get_loss_fn(config.training.loss)
    logger.info(f"Loss function: {config.training.loss}")

    # Training loop
    logger.info(f"Training for {config.training.epochs} epochs...")
    for epoch in range(config.training.epochs + 1):
        if epoch % config.wandb.test_interval == 0:
            test_loss, vis_grid = evaluate(
                embedder, renderer, test_loader, device,
                vis_batch_size=config.wandb.vis_batch_size,
                loss_fn=loss_fn,
            )
            log = {"test_loss": test_loss}
            if vis_grid is not None:
                log["vis/target_vs_pred"] = vis_grid
            wandb.log(log, step=epoch)
            logger.info(
                f"Epoch {epoch}/{config.training.epochs} | test_loss={test_loss:.6f}"
            )
        if epoch >= config.training.epochs:
            break
        train_loss = train_epoch(embedder, renderer, train_loader, optimizer, device, loss_fn=loss_fn)
        # scheduler.step()
        # current_lr = scheduler.get_last_lr()[0]
        current_lr = config.training.learning_rate

        if epoch % config.wandb.log_interval == 0:
            wandb.log({"train_loss": train_loss, "lr": current_lr}, step=epoch)
            logger.info(
                f"Epoch {epoch}/{config.training.epochs} | "
                f"train_loss={train_loss:.6f} | lr={current_lr:.2e}"
            )

    # Final evaluation and save
    final_test_loss = evaluate(embedder, renderer, test_loader, device, loss_fn=loss_fn)
    wandb.log({"final_test_loss": final_test_loss}, step=config.training.epochs)
    logger.info(f"Final test loss: {final_test_loss:.6f}")

    save_checkpoint(
        run_dir, embedder, renderer, config,
        epoch=config.training.epochs,
        test_loss=final_test_loss,
        name="final",
    )
    logger.info(f"Models saved to {run_dir}/final_{{embedder,renderer}}.pt")

    wandb.finish()
    logger.info(f"Done. All outputs at: {run_dir}")


if __name__ == "__main__":
    main()
