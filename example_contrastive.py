import logging
from pathlib import Path

import hydra
import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, TorchDynamoPlugin
from omegaconf import DictConfig, OmegaConf

import wandb
from src.example_contrastive.config import ContrastiveConfig
from src.example_contrastive.run import ContrastiveRun
from src.example_contrastive.setup import (
    embed_similarity_matrix,
    evaluate,
    similarity_grid_figure,
    train_epoch,
)
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401


@hydra.main(version_base=None, config_path="config", config_name="example_contrastive")
def main(hydra_cfg: DictConfig) -> None:
    cfg = ContrastiveConfig(**OmegaConf.to_container(hydra_cfg, resolve=True))

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        dynamo_plugin=(
            TorchDynamoPlugin(backend="inductor", mode="default")
            if cfg.training.compile
            else None
        ),
        kwargs_handlers=[ddp_kwargs],
    )
    device = accelerator.device

    # Keep the global batch size constant across any number of GPUs.
    per_process_batch_size = cfg.training.batch_size // accelerator.num_processes

    # Main process creates the run directory and configures file+stream logging.
    # Workers silence their root logger so all logger.info() calls below are
    # unconditional — output is simply swallowed on non-main processes.
    if accelerator.is_main_process:
        run_dir = ContrastiveRun.setup_run_dir(cfg.name)
        logger = ContrastiveRun.setup_logging(run_dir)
    else:
        run_dir = None
        logging.getLogger().handlers = [logging.NullHandler()]
        logger = logging.getLogger(__name__)

    logger.info(
        f"Using device: {device}  |  compile={cfg.training.compile}  |  "
        f"processes={accelerator.num_processes}  |  "
        f"batch_size={cfg.training.batch_size} global / {per_process_batch_size} per-process"
    )

    # Synchronise all processes, then broadcast run_dir from rank 0.
    accelerator.wait_for_everyone()
    if accelerator.num_processes > 1:
        objs = [run_dir]
        torch.distributed.broadcast_object_list(objs, src=0)
        run_dir = Path(objs[0])

    run = ContrastiveRun.new(
        cfg,
        device,
        run_dir=run_dir,
        logger=logger,
        batch_size=per_process_batch_size,
        seed_hash=accelerator.process_index,
    )

    # Save config only once (filesystem write — main process only).
    if accelerator.is_main_process:
        with open(run_dir / "config.yaml", "w") as f:
            yaml.dump(cfg.model_dump(), f)
        logger.info(f"Config saved to {run_dir / 'config.yaml'}")

    # Wrap models, optimizer and dataloaders with Accelerate so that
    # torch.compile (if enabled) and device placement are handled uniformly.
    (
        run.stroke_embedder,
        run.image_embedder,
        run.example_learner,
        run.optimizer,
        run.train_loader,
        run.test_loader,
    ) = accelerator.prepare(
        run.stroke_embedder,
        run.image_embedder,
        run.example_learner,
        run.optimizer,
        run.train_loader,
        run.test_loader,
    )
    if run.unseen_loader is not None:
        run.unseen_loader = accelerator.prepare(run.unseen_loader)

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

    # WandB — only initialise on the main process; workers use disabled mode.
    if accelerator.is_main_process and not cfg.wandb.disabled:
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
    else:
        wandb.init(mode="disabled")
        if cfg.wandb.disabled:
            logger.info("WandB disabled")

    def _reduce(loss: float, pos_sim: float, neg_sim: float) -> tuple[float, float, float]:
        """Average scalar metrics across all processes."""
        if accelerator.num_processes == 1:
            return loss, pos_sim, neg_sim
        t = torch.tensor([loss, pos_sim, neg_sim], device=device)
        t = accelerator.reduce(t, reduction="mean")
        return t[0].item(), t[1].item(), t[2].item()

    # Training loop
    logger.info(f"Training for {cfg.training.epochs} epochs...")
    for epoch in range(cfg.training.epochs + 1):

        # Evaluation at epoch 0 gives an untrained baseline
        if epoch % cfg.wandb.test_interval == 0:
            test_loss, test_pos_sim, test_neg_sim = _reduce(*evaluate(
                run.stroke_embedder,
                run.image_embedder,
                run.example_learner,
                run.test_loader,
                device,
                cfg.temperature,
                loss_type=cfg.loss_type,
            ))
            log_dict: dict = {
                "test_loss":    test_loss,
                "test_pos_sim": test_pos_sim,
                "test_neg_sim": test_neg_sim,
            }

            unseen_loss = None
            if run.unseen_loader is not None:
                unseen_loss, unseen_pos_sim, unseen_neg_sim = _reduce(*evaluate(
                    run.stroke_embedder,
                    run.image_embedder,
                    run.example_learner,
                    run.unseen_loader,
                    device,
                    cfg.temperature,
                    loss_type=cfg.loss_type,
                ))
                log_dict["unseen_test_loss"]    = unseen_loss
                log_dict["unseen_test_pos_sim"] = unseen_pos_sim
                log_dict["unseen_test_neg_sim"] = unseen_neg_sim

            wandb.log(log_dict, step=epoch)

            if accelerator.is_main_process and not cfg.wandb.disabled:
                import matplotlib.pyplot as plt
                sim, labels = embed_similarity_matrix(
                    run.stroke_embedder,
                    run.image_embedder,
                    run.example_learner,
                    run.dataset,
                    device,
                )
                fig = similarity_grid_figure(sim, labels, title="sim_grid/train")
                wandb.log({"sim_grid/train": wandb.Image(fig)}, step=epoch)
                plt.close(fig)

                if run.unseen_dataset is not None:
                    sim_u, labels_u = embed_similarity_matrix(
                        run.stroke_embedder,
                        run.image_embedder,
                        run.example_learner,
                        run.unseen_dataset,
                        device,
                    )
                    fig_u = similarity_grid_figure(sim_u, labels_u, title="sim_grid/unseen")
                    wandb.log({"sim_grid/unseen": wandb.Image(fig_u)}, step=epoch)
                    plt.close(fig_u)

            unseen_suffix = (
                f" | unseen_test_loss={unseen_loss:.6f}"
                if unseen_loss is not None
                else ""
            )
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"test_loss={test_loss:.6f} pos_sim={test_pos_sim:.3f} neg_sim={test_neg_sim:.3f}"
                f"{unseen_suffix}"
            )

        if epoch >= cfg.training.epochs:
            break

        run.dataset.update_epoch(epoch)
        train_loss, train_pos_sim, train_neg_sim = _reduce(*train_epoch(
            run.stroke_embedder,
            run.image_embedder,
            run.example_learner,
            run.train_loader,
            run.optimizer,
            device,
            temperature=cfg.temperature,
            loss_type=cfg.loss_type,
            grad_clip=cfg.training.grad_clip,
        ))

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
    final_test_loss, final_pos_sim, final_neg_sim = _reduce(*evaluate(
        run.stroke_embedder,
        run.image_embedder,
        run.example_learner,
        run.test_loader,
        device,
        cfg.temperature,
        loss_type=cfg.loss_type,
    ))
    final_log: dict = {
        "model/final_test_loss": final_test_loss,
        "model/final_pos_sim":   final_pos_sim,
        "model/final_neg_sim":   final_neg_sim,
    }

    final_unseen_loss = None
    if run.unseen_loader is not None:
        final_unseen_loss, final_unseen_pos_sim, final_unseen_neg_sim = _reduce(*evaluate(
            run.stroke_embedder,
            run.image_embedder,
            run.example_learner,
            run.unseen_loader,
            device,
            cfg.temperature,
            loss_type=cfg.loss_type,
        ))
        final_log["model/final_unseen_test_loss"]    = final_unseen_loss
        final_log["model/final_unseen_pos_sim"]      = final_unseen_pos_sim
        final_log["model/final_unseen_neg_sim"] = final_unseen_neg_sim

    wandb.log(final_log, step=cfg.training.epochs)
    if final_unseen_loss is not None:
        logger.info(f"Final unseen test loss: {final_unseen_loss:.6f}")
    logger.info(f"Final test loss: {final_test_loss:.6f}")

    # Checkpoint — filesystem write, main process only.
    if accelerator.is_main_process:
        # Unwrap DDP/compile wrappers before saving.
        run.stroke_embedder = accelerator.unwrap_model(run.stroke_embedder, keep_torch_compile=False)
        run.image_embedder  = accelerator.unwrap_model(run.image_embedder,  keep_torch_compile=False)
        run.example_learner = accelerator.unwrap_model(run.example_learner, keep_torch_compile=False)
        run.save_checkpoint(epoch=cfg.training.epochs, test_loss=final_test_loss)
        logger.info(f"Models saved to {run.run_dir}/final/{{stroke_embedder,image_embedder,example_learner}}/")

    wandb.finish()
    logger.info(f"Done. All outputs at: {run.run_dir}")


if __name__ == "__main__":
    main()
