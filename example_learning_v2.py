import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

import wandb
from src.example_learning_v2.config import ExampleLearningV2Config
from src.example_learning_v2.run import ExampleLearningV2Run
from src.example_learning_v2.setup import evaluate, train_epoch
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401


@hydra.main(version_base=None, config_path="config", config_name="example_learning_v2")
def main(hydra_cfg: DictConfig) -> None:
    cfg = ExampleLearningV2Config(**OmegaConf.to_container(hydra_cfg, resolve=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = ExampleLearningV2Run.setup_run_dir(cfg.name)
    logger  = ExampleLearningV2Run.setup_logging(run_dir)
    logger.info(f"Using device: {device}")

    run = ExampleLearningV2Run.new(cfg, device, run_dir=run_dir, logger=logger)

    logger.info(
        f"Dataset: {run.dataset.config.length} data points | "
        f"train={cfg.training.train_size}, test={cfg.training.test_size} | "
        f"num_examples={cfg.num_examples}, num_query={cfg.num_query}"
    )
    logger.info(f"Scheduler: {cfg.training.scheduler}  warmup: {cfg.training.warmup_epochs} epochs")
    logger.info(
        f"LRs — stroke_embedder={cfg.training.lr_stroke_embedder:.2e} | "
        f"image_embedder={cfg.training.lr_image_embedder:.2e} | "
        f"example_learner={cfg.training.lr_example_learner:.2e} | "
        f"renderer={cfg.training.lr_renderer:.2e}"
    )

    # WandB
    if cfg.wandb.disabled:
        wandb.init(mode="disabled")
        logger.info("WandB disabled")
    else:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.name or cfg.name or None,
            notes=cfg.wandb.notes,
            tags=cfg.wandb.tags,
            config={"run_dir": str(run_dir.resolve()), **cfg.model_dump()},
        )
        total_params = sum(
            sum(p.numel() for p in m.parameters())
            for m in [run.stroke_embedder, run.image_embedder,
                      run.example_learner, run.renderer]
        )
        wandb.log({"model/total_params": total_params}, step=0)

    freeze_epochs = cfg.training.example_learner_freeze_epochs
    if freeze_epochs > 0:
        run.example_learner.requires_grad_(False)
        logger.info(
            f"Example learner frozen for first {freeze_epochs} epoch(s) "
            f"(pretrained checkpoint protection)."
        )

    # Training loop
    logger.info(f"Training for {cfg.training.epochs} epochs...")
    for epoch in range(cfg.training.epochs + 1):

        # Evaluation (including epoch 0 for a pretrained baseline)
        if epoch % cfg.wandb.test_interval == 0:
            test_loss, examples_img, queries_img = evaluate(
                run.stroke_embedder, run.image_embedder,
                run.example_learner, run.renderer,
                run.test_loader, run.device,
                vae=run.vae,
                vis_batch_size=cfg.wandb.vis_batch_size,
            )
            no_cond_loss, _, _ = evaluate(
                run.stroke_embedder, run.image_embedder,
                run.example_learner, run.renderer,
                run.test_loader, run.device,
                zero_cond=True,
            )

            log_dict: dict = {"test_loss": test_loss, "no_cond_loss": no_cond_loss}
            if examples_img is not None:
                log_dict["vis/examples"] = examples_img
            if queries_img is not None:
                log_dict["vis/queries"] = queries_img

            if run.unseen_loader is not None:
                unseen_loss, unseen_examples_img, unseen_queries_img = evaluate(
                    run.stroke_embedder, run.image_embedder,
                    run.example_learner, run.renderer,
                    run.unseen_loader, run.device,
                    vae=run.vae,
                    vis_batch_size=cfg.wandb.vis_batch_size,
                )
                log_dict["unseen_test_loss"] = unseen_loss
                if unseen_examples_img is not None:
                    log_dict["vis/unseen_examples"] = unseen_examples_img
                if unseen_queries_img is not None:
                    log_dict["vis/unseen_queries"] = unseen_queries_img

            wandb.log(log_dict, step=epoch)
            unseen_suffix = (
                f" | unseen_test_loss={unseen_loss:.6f}"
                if run.unseen_loader is not None else ""
            )
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | test_loss={test_loss:.6f}{unseen_suffix}"
            )

        if epoch >= cfg.training.epochs:
            break

        if freeze_epochs > 0 and epoch == freeze_epochs:
            run.example_learner.requires_grad_(True)
            logger.info(f"Example learner unfrozen at epoch {epoch}.")

        run.dataset.update_epoch(epoch)
        train_loss = train_epoch(
            run.stroke_embedder, run.image_embedder,
            run.example_learner, run.renderer,
            run.train_loader, run.optimizer, run.device,
            grad_clip=cfg.training.grad_clip,
        )

        if run.scheduler is not None:
            run.scheduler.step()
            current_lrs = [pg["lr"] for pg in run.optimizer.param_groups]
            lr_log = {
                "lr/stroke_embedder":  current_lrs[0],
                "lr/image_embedder":   current_lrs[1],
                "lr/example_learner":  current_lrs[2],
                "lr/renderer":         current_lrs[3],
            }
        else:
            lr_log = {"lr": cfg.training.lr_example_learner}

        if epoch % cfg.wandb.log_interval == 0:
            wandb.log({"train_loss": train_loss, **lr_log}, step=epoch)
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"train_loss={train_loss:.6f} | "
                f"lr_el={lr_log.get('lr/example_learner', lr_log.get('lr')):.2e}"
            )

    # Final save
    final_test_loss, _, _ = evaluate(
        run.stroke_embedder, run.image_embedder,
        run.example_learner, run.renderer,
        run.test_loader, run.device,
        vae=run.vae,
    )
    final_no_cond_loss, _, _ = evaluate(
        run.stroke_embedder, run.image_embedder,
        run.example_learner, run.renderer,
        run.test_loader, run.device,
        zero_cond=True,
    )
    final_log: dict = {
        "model/final_test_loss": final_test_loss,
        "model/final_no_cond_loss": final_no_cond_loss,
    }

    if run.unseen_loader is not None:
        final_unseen_loss, _, _ = evaluate(
            run.stroke_embedder, run.image_embedder,
            run.example_learner, run.renderer,
            run.unseen_loader, run.device,
            vae=run.vae,
        )
        final_log["model/final_unseen_test_loss"] = final_unseen_loss
        logger.info(f"Final unseen test loss: {final_unseen_loss:.6f}")

    wandb.log(final_log, step=cfg.training.epochs)
    logger.info(f"Final test loss: {final_test_loss:.6f}")

    run.save_checkpoint(
        epoch=cfg.training.epochs,
        test_loss=final_test_loss,
        name="final",
    )

    wandb.finish()
    logger.info(f"Done. All outputs at: {run.run_dir}")


if __name__ == "__main__":
    main()
