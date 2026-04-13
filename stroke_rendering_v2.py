import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

import wandb
from src.stroke_rendering_v2.config import StrokeRenderingV2Config
from src.stroke_rendering_v2.run import StrokeRenderingV2Run
from src.stroke_rendering_v2.setup import evaluate, get_loss_fn, save_checkpoint, train_epoch
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401


@hydra.main(version_base=None, config_path="config", config_name="stroke_rendering_v2")
def main(hydra_cfg: DictConfig) -> None:
    cfg = StrokeRenderingV2Config(**OmegaConf.to_container(hydra_cfg, resolve=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create run directory first so we can attach file logging before any setup.
    run_dir = StrokeRenderingV2Run.setup_run_dir(cfg.name)
    logger = StrokeRenderingV2Run.setup_logging(run_dir)
    logger.info(f"Using device: {device}")

    run = StrokeRenderingV2Run.new(cfg, device, run_dir=run_dir, logger=logger)

    logger.info(
        f"Dataset: {run.dataset.config.length} samples | "
        f"train={run.cfg.training.train_size}, test={run.cfg.training.test_size} | "
        f"output_space={run.cfg.output_space}"
    )
    logger.info(f"LR scheduler: {run.cfg.training.scheduler}")
    logger.info(f"Loss function: {run.cfg.training.loss}")

    # WandB init
    if run.cfg.wandb.disabled:
        wandb.init(mode="disabled")
        logger.info("WandB disabled")
    else:
        wandb.init(
            project=run.cfg.wandb.project,
            entity=run.cfg.wandb.entity,
            name=run.cfg.wandb.name or run.cfg.name,
            notes=run.cfg.wandb.notes,
            tags=run.cfg.wandb.tags,
            config=run.cfg.model_dump(),
        )
        wandb.log(
            {
                "model/embedder_params": sum(p.numel() for p in run.embedder.parameters()),
                "model/renderer_params": sum(p.numel() for p in run.renderer.parameters()),
            },
            step=0,
        )

    loss_fn = get_loss_fn(run.cfg.training.loss)

    # Training loop
    logger.info(f"Training for {run.cfg.training.epochs} epochs...")
    for epoch in range(run.cfg.training.epochs + 1):
        if epoch % run.cfg.wandb.test_interval == 0:
            test_loss, vis_grid = evaluate(
                run.embedder, run.renderer, run.test_loader, run.device,
                vis_batch_size=run.cfg.wandb.vis_batch_size,
                loss_fn=loss_fn,
                output_space=run.cfg.output_space,
                vae=run.vae,
                augment=run.augment,
            )
            log_dict = {"test_loss": test_loss}
            if vis_grid is not None:
                log_dict["vis/target_vs_pred"] = vis_grid
            wandb.log(log_dict, step=epoch)
            logger.info(f"Epoch {epoch}/{run.cfg.training.epochs} | test_loss={test_loss:.6f}")

        if epoch >= run.cfg.training.epochs:
            break

        train_loss = train_epoch(
            run.embedder, run.renderer, run.train_loader, run.optimizer, run.device,
            loss_fn=loss_fn,
            output_space=run.cfg.output_space,
            augment=run.augment,
        )
        if run.scheduler is not None:
            run.scheduler.step()
            current_lr = run.scheduler.get_last_lr()[0]
        else:
            current_lr = run.cfg.training.learning_rate

        if epoch % run.cfg.wandb.log_interval == 0:
            wandb.log({"train_loss": train_loss, "lr": current_lr}, step=epoch)
            logger.info(
                f"Epoch {epoch}/{run.cfg.training.epochs} | "
                f"train_loss={train_loss:.6f} | lr={current_lr:.2e}"
            )

    # Final evaluation and save
    final_test_loss = evaluate(
        run.embedder, run.renderer, run.test_loader, run.device,
        loss_fn=loss_fn,
        output_space=run.cfg.output_space,
        augment=run.augment,
    )
    wandb.log({"final_test_loss": final_test_loss}, step=run.cfg.training.epochs)
    logger.info(f"Final test loss: {final_test_loss:.6f}")

    save_checkpoint(
        run.run_dir, run.embedder, run.renderer, run.cfg.model_dump(),
        epoch=run.cfg.training.epochs,
        test_loss=final_test_loss,
        name="final",
    )
    logger.info(f"Models saved to {run.run_dir}/final_{{embedder,renderer}}.pt")

    wandb.finish()
    logger.info(f"Done. All outputs at: {run.run_dir}")


if __name__ == "__main__":
    main()
