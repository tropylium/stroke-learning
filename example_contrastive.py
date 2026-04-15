import hydra
import torch
from omegaconf import DictConfig, OmegaConf

import wandb
from src.example_contrastive.config import ContrastiveConfig
from src.example_contrastive.run import ContrastiveRun
from src.example_contrastive.setup import (
    embed_similarity_matrix,
    evaluate,
    save_checkpoint,
    similarity_grid_figure,
    train_epoch,
)
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401


@hydra.main(version_base=None, config_path="config", config_name="example_contrastive")
def main(hydra_cfg: DictConfig) -> None:
    cfg = ContrastiveConfig(**OmegaConf.to_container(hydra_cfg, resolve=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = ContrastiveRun.setup_run_dir(cfg.name)
    logger  = ContrastiveRun.setup_logging(run_dir)
    logger.info(f"Using device: {device}")

    run = ContrastiveRun.new(cfg, device, run_dir=run_dir, logger=logger)

    logger.info(
        f"Dataset: {run.dataset.config.length} data points | "
        f"train={cfg.training.train_size}, test={cfg.training.test_size} | "
        f"num_examples={cfg.num_examples}, temperature={cfg.temperature}, "
        f"loss_type={cfg.loss_type}"
    )
    logger.info(f"Scheduler: {cfg.training.scheduler}  warmup: {cfg.training.warmup_epochs} epochs")
    logger.info(
        f"LRs — stroke_embedder={cfg.training.lr_stroke_embedder:.2e} | "
        f"image_embedder={cfg.training.lr_image_embedder:.2e} | "
        f"example_learner={cfg.training.lr_example_learner:.2e}"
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
            for m in [run.stroke_embedder, run.image_embedder, run.example_learner]
        )
        wandb.log({"model/total_params": total_params}, step=0)

    # Training loop
    logger.info(f"Training for {cfg.training.epochs} epochs...")
    for epoch in range(cfg.training.epochs + 1):

        # Evaluation at epoch 0 gives an untrained baseline
        if epoch % cfg.wandb.test_interval == 0:
            test_loss, test_pos_sim, test_neg_sim = evaluate(
                run.stroke_embedder, run.image_embedder, run.example_learner,
                run.test_loader, run.device, cfg.temperature,
                loss_type=cfg.loss_type,
            )
            log_dict: dict = {
                "test_loss":    test_loss,
                "test_pos_sim": test_pos_sim,
                "test_neg_sim": test_neg_sim,
            }

            if run.unseen_loader is not None:
                unseen_loss, unseen_pos_sim, unseen_neg_sim = evaluate(
                    run.stroke_embedder, run.image_embedder, run.example_learner,
                    run.unseen_loader, run.device, cfg.temperature,
                    loss_type=cfg.loss_type,
                )
                log_dict["unseen_test_loss"]    = unseen_loss
                log_dict["unseen_test_pos_sim"] = unseen_pos_sim
                log_dict["unseen_test_neg_sim"] = unseen_neg_sim

            wandb.log(log_dict, step=epoch)

            if not cfg.wandb.disabled:
                import matplotlib.pyplot as plt
                sim, labels = embed_similarity_matrix(
                    run.stroke_embedder, run.image_embedder, run.example_learner,
                    run.dataset, run.device,
                )
                fig = similarity_grid_figure(sim, labels, title="sim_grid/train")
                wandb.log({"sim_grid/train": wandb.Image(fig)}, step=epoch)
                plt.close(fig)

                if run.unseen_dataset is not None:
                    sim_u, labels_u = embed_similarity_matrix(
                        run.stroke_embedder, run.image_embedder, run.example_learner,
                        run.unseen_dataset, run.device,
                    )
                    fig_u = similarity_grid_figure(sim_u, labels_u, title="sim_grid/unseen")
                    wandb.log({"sim_grid/unseen": wandb.Image(fig_u)}, step=epoch)
                    plt.close(fig_u)

            unseen_suffix = (
                f" | unseen_test_loss={unseen_loss:.6f}"
                if run.unseen_loader is not None else ""
            )
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"test_loss={test_loss:.6f} pos_sim={test_pos_sim:.3f} neg_sim={test_neg_sim:.3f}"
                f"{unseen_suffix}"
            )

        if epoch >= cfg.training.epochs:
            break

        run.dataset.update_epoch(epoch)
        train_loss, train_pos_sim, train_neg_sim = train_epoch(
            run.stroke_embedder, run.image_embedder, run.example_learner,
            run.train_loader, run.optimizer, run.device,
            temperature=cfg.temperature,
            loss_type=cfg.loss_type,
            grad_clip=cfg.training.grad_clip,
        )

        if run.scheduler is not None:
            run.scheduler.step()
            current_lrs = [pg["lr"] for pg in run.optimizer.param_groups]
            lr_log = {
                "lr/stroke_embedder":  current_lrs[0],
                "lr/image_embedder":   current_lrs[1],
                "lr/example_learner":  current_lrs[2],
            }
        else:
            lr_log = {"lr": cfg.training.lr_example_learner}

        if epoch % cfg.wandb.log_interval == 0:
            wandb.log({
                "train_loss":    train_loss,
                "train_pos_sim": train_pos_sim,
                "train_neg_sim": train_neg_sim,
                **lr_log,
            }, step=epoch)
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"train_loss={train_loss:.6f} pos_sim={train_pos_sim:.3f} neg_sim={train_neg_sim:.3f} | "
                f"lr_el={lr_log.get('lr/example_learner', lr_log.get('lr')):.2e}"
            )

    # Final evaluation and checkpoint
    final_test_loss, final_pos_sim, final_neg_sim = evaluate(
        run.stroke_embedder, run.image_embedder, run.example_learner,
        run.test_loader, run.device, cfg.temperature,
        loss_type=cfg.loss_type,
    )
    final_log: dict = {
        "model/final_test_loss": final_test_loss,
        "model/final_pos_sim":   final_pos_sim,
        "model/final_neg_sim":   final_neg_sim,
    }

    if run.unseen_loader is not None:
        final_unseen_loss, final_unseen_pos_sim, final_unseen_neg_sim = evaluate(
            run.stroke_embedder, run.image_embedder, run.example_learner,
            run.unseen_loader, run.device, cfg.temperature,
            loss_type=cfg.loss_type,
        )
        final_log["model/final_unseen_test_loss"]    = final_unseen_loss
        final_log["model/final_unseen_pos_sim"]      = final_unseen_pos_sim
        final_log["model/final_unseen_neg_sim"]      = final_unseen_neg_sim
        logger.info(f"Final unseen test loss: {final_unseen_loss:.6f}")

    wandb.log(final_log, step=cfg.training.epochs)
    logger.info(f"Final test loss: {final_test_loss:.6f}")

    save_checkpoint(
        run.run_dir,
        run.stroke_embedder, run.image_embedder, run.example_learner,
        cfg.model_dump(),
        epoch=cfg.training.epochs,
        test_loss=final_test_loss,
        name="final",
    )
    logger.info(
        f"Models saved to {run.run_dir}/final_{{stroke_embedder,image_embedder,"
        f"example_learner}}.pt"
    )

    wandb.finish()
    logger.info(f"Done. All outputs at: {run.run_dir}")


if __name__ == "__main__":
    main()
