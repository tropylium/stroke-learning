import logging
from pathlib import Path

import hydra
import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, TorchDynamoPlugin
from omegaconf import DictConfig, OmegaConf

import wandb
from src.example_learning_v2.config import ExampleLearningV2Config
from src.example_learning_v2.run import ExampleLearningV2Run
from src.example_learning_v2.setup import evaluate, train_epoch
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401


@hydra.main(version_base=None, config_path="config", config_name="example_learning_v2")
def main(hydra_cfg: DictConfig) -> None:
    cfg = ExampleLearningV2Config(**OmegaConf.to_container(hydra_cfg, resolve=True))

    # find_unused_parameters=True so DDP tolerates the (frozen) example learner
    # during training.example_learner_freeze_epochs and the zero_cond eval path.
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

    # Main process creates the run directory and configures logging.
    # Workers silence their root logger so all logger.info() calls below are
    # unconditional — output is simply swallowed on non-main processes.
    if accelerator.is_main_process:
        run_dir = ExampleLearningV2Run.setup_run_dir(cfg.name, root=cfg.run_dir_root)
        logger  = ExampleLearningV2Run.setup_logging(run_dir)
    else:
        run_dir = None
        logging.getLogger().handlers = [logging.NullHandler()]
        logger = logging.getLogger(__name__)

    logger.info(
        f"Using device: {device}  |  compile={cfg.training.compile}  |  "
        f"processes={accelerator.num_processes}  |  "
        f"batch_size={cfg.training.batch_size} global / {per_process_batch_size} per-process"
    )

    # Synchronise, then broadcast run_dir from rank 0.
    accelerator.wait_for_everyone()
    if accelerator.num_processes > 1:
        objs = [run_dir]
        torch.distributed.broadcast_object_list(objs, src=0)
        run_dir = Path(objs[0])

    run = ExampleLearningV2Run.new(
        cfg,
        device,
        run_dir=run_dir,
        logger=logger,
        batch_size=per_process_batch_size,
        seed_hash=accelerator.process_index,
    )

    if accelerator.is_main_process:
        with open(run_dir / "config.yaml", "w") as f:
            yaml.dump(cfg.model_dump(), f)
        logger.info(f"Config saved to {run_dir / 'config.yaml'}")

    # Wrap models, optimizer and dataloaders with Accelerate so torch.compile
    # (if enabled) and device placement are handled uniformly.
    (
        run.stroke_embedder,
        run.image_embedder,
        run.example_learner,
        run.renderer,
        run.optimizer,
        run.train_loader,
        run.test_loader,
    ) = accelerator.prepare(
        run.stroke_embedder,
        run.image_embedder,
        run.example_learner,
        run.renderer,
        run.optimizer,
        run.train_loader,
        run.test_loader,
    )
    if run.unseen_loader is not None:
        run.unseen_loader = accelerator.prepare(run.unseen_loader)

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
    logger.info(
        f"Loss: MSE(recon) + {cfg.training.lambda_contrastive} * SupCon(z) "
        f"| temperature={cfg.temperature} | wd={cfg.training.weight_decay}"
    )

    # WandB — main process only; workers get disabled mode so wandb.log is a no-op.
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
            for m in [run.stroke_embedder, run.image_embedder,
                      run.example_learner, run.renderer]
        )
        wandb.log({"model/total_params": total_params}, step=0)
    else:
        wandb.init(mode="disabled")
        if cfg.wandb.disabled:
            logger.info("WandB disabled")

    def _reduce(metrics: dict[str, float]) -> dict[str, float]:
        """Average a dict of scalar metrics across all processes."""
        if accelerator.num_processes == 1:
            return metrics
        keys = list(metrics.keys())
        t = torch.tensor([metrics[k] for k in keys], device=device)
        t = accelerator.reduce(t, reduction="mean")
        return {k: t[i].item() for i, k in enumerate(keys)}

    def _run_evaluate(loader, with_vis: bool, zero_cond: bool = False):
        """Run evaluate on a prepared loader, reduce metrics, return main-only vis."""
        vis_bs = cfg.wandb.vis_batch_size if (with_vis and accelerator.is_main_process) else None
        metrics, ex_img, q_img = evaluate(
            run.stroke_embedder, run.image_embedder,
            run.example_learner, run.renderer,
            loader, device,
            temperature=cfg.temperature,
            lambda_contrastive=cfg.training.lambda_contrastive,
            vae=run.vae if vis_bs is not None else None,
            vis_batch_size=vis_bs,
            zero_cond=zero_cond,
        )
        return _reduce(metrics), ex_img, q_img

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
            test,        ex_img, q_img = _run_evaluate(run.test_loader, with_vis=True)
            no_cond,     _,      _     = _run_evaluate(run.test_loader, with_vis=False, zero_cond=True)

            log_dict: dict = {
                **{f"test_{k}": v for k, v in test.items()},
                "no_cond_loss": no_cond["loss"],  # cond=0, SupCon is undefined
            }
            if ex_img is not None:
                log_dict["vis/examples"] = ex_img
            if q_img is not None:
                log_dict["vis/queries"] = q_img

            unseen = None
            if run.unseen_loader is not None:
                unseen, u_ex, u_q = _run_evaluate(run.unseen_loader, with_vis=True)
                log_dict.update({f"unseen_test_{k}": v for k, v in unseen.items()})
                if u_ex is not None:
                    log_dict["vis/unseen_examples"] = u_ex
                if u_q is not None:
                    log_dict["vis/unseen_queries"] = u_q

            wandb.log(log_dict, step=epoch)
            unseen_suffix = (
                f" | unseen_loss={unseen['loss']:.6f}" if unseen is not None else ""
            )
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"test_loss={test['loss']:.6f} "
                f"(c={test['loss_contrastive']:.4f}) "
                f"pos/neg={test['pos_sim']:.3f}/{test['neg_sim']:.3f} "
                f"no_cond={no_cond['loss']:.6f}"
                f"{unseen_suffix}"
            )

        if epoch >= cfg.training.epochs:
            break

        if freeze_epochs > 0 and epoch == freeze_epochs:
            run.example_learner.requires_grad_(True)
            logger.info(f"Example learner unfrozen at epoch {epoch}.")

        run.dataset.update_epoch(epoch)
        train = _reduce(train_epoch(
            run.stroke_embedder, run.image_embedder,
            run.example_learner, run.renderer,
            run.train_loader, run.optimizer, device,
            temperature=cfg.temperature,
            lambda_contrastive=cfg.training.lambda_contrastive,
            grad_clip=cfg.training.grad_clip,
        ))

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
            wandb.log({
                **{f"train_{k}": v for k, v in train.items()},
                **lr_log,
            }, step=epoch)
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"train_loss={train['loss']:.6f} "
                f"(c={train['loss_contrastive']:.4f}) "
                f"pos/neg={train['pos_sim']:.3f}/{train['neg_sim']:.3f} | "
                f"lr_el={lr_log.get('lr/example_learner', lr_log.get('lr')):.2e}"
            )

    # Final evaluation and checkpoint
    final,         _, _ = _run_evaluate(run.test_loader, with_vis=False)
    final_no_cond, _, _ = _run_evaluate(run.test_loader, with_vis=False, zero_cond=True)
    final_log: dict = {
        **{f"model/final_test_{k}": v for k, v in final.items()},
        "model/final_no_cond_loss": final_no_cond["loss"],
    }

    final_unseen = None
    if run.unseen_loader is not None:
        final_unseen, _, _ = _run_evaluate(run.unseen_loader, with_vis=False)
        final_log.update({f"model/final_unseen_test_{k}": v for k, v in final_unseen.items()})
        logger.info(f"Final unseen test loss: {final_unseen['loss']:.6f}")

    wandb.log(final_log, step=cfg.training.epochs)
    logger.info(
        f"Final test_loss={final['loss']:.6f} "
        f"(c={final['loss_contrastive']:.4f}) | "
        f"no_cond={final_no_cond['loss']:.6f}"
    )

    # Checkpoint — filesystem write, main process only.
    if accelerator.is_main_process:
        # Unwrap DDP/compile wrappers before saving.
        run.stroke_embedder = accelerator.unwrap_model(run.stroke_embedder, keep_torch_compile=False)
        run.image_embedder  = accelerator.unwrap_model(run.image_embedder,  keep_torch_compile=False)
        run.example_learner = accelerator.unwrap_model(run.example_learner, keep_torch_compile=False)
        run.renderer        = accelerator.unwrap_model(run.renderer,        keep_torch_compile=False)
        run.save_checkpoint(
            epoch=cfg.training.epochs,
            test_loss=final["loss"],
            name="final",
        )

    wandb.finish()
    logger.info(f"Done. All outputs at: {run.run_dir}")


if __name__ == "__main__":
    main()
