import logging
from pathlib import Path

import hydra
import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, TorchDynamoPlugin, set_seed
from omegaconf import DictConfig, OmegaConf

import wandb
from src.example_contrastive.config import ContrastiveConfig
from src.example_contrastive.run import ContrastiveRun
from src.example_contrastive.setup import (
    cross_pool_neg_sim,
    cross_pool_similarity_matrix,
    embed_similarity_matrix,
    evaluate,
    reconstruction_grid_figure,
    sample_eval_views,
    similarity_grid_plotly,
    train_epoch,
)
from src.strokes_v2 import strokes as _register_strokes  # noqa: F401


@hydra.main(version_base=None, config_path="config", config_name="example_contrastive")
def main(hydra_cfg: DictConfig) -> None:
    cfg = ContrastiveConfig(**OmegaConf.to_container(hydra_cfg, resolve=True))

    ddp_kwargs = DistributedDataParallelKwargs(static_graph=True)
    accelerator = Accelerator(
        dynamo_plugin=(
            TorchDynamoPlugin(backend="inductor", mode="default")
            if cfg.training.compile
            else None
        ),
        kwargs_handlers=[ddp_kwargs],
    )
    device = accelerator.device

    # Seed torch / numpy / random / CUDA on every rank with the SAME seed so
    # model parameter initialisation is identical across ranks (a prerequisite
    # for DDP — otherwise the initial broadcast from rank 0 silently discards
    # each rank's random init).  Per-rank variation of the dataset RNG is
    # handled separately via ``seed_hash=accelerator.process_index`` below.
    set_seed(cfg.seed)

    # Keep the global batch size constant across any number of GPUs.
    per_process_batch_size = cfg.training.batch_size // accelerator.num_processes

    # Main process creates the run directory and configures file+stream logging.
    # Workers silence their root logger so all logger.info() calls below are
    # unconditional — output is simply swallowed on non-main processes.
    if accelerator.is_main_process:
        run_dir = ContrastiveRun.setup_run_dir(cfg.name, root=cfg.run_dir_root)
        logger = ContrastiveRun.setup_logging(run_dir)
    else:
        run_dir = None
        logging.getLogger().handlers = [logging.NullHandler()]
        logger = logging.getLogger(__name__)

    logger.info(
        f"Using device: {device}  |  compile={cfg.training.compile}  |  "
        f"processes={accelerator.num_processes}  |  "
        f"batch_size={cfg.training.batch_size} global / {per_process_batch_size} per-process  |  "
        f"seed={cfg.seed} (dataset_seed={cfg.dataset_seed})"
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

    # Per-stroke contrastive-eligibility mask.  Indexed by stroke_idx, so
    # ``stroke_is_contrastive[stroke_idx]`` yields the per-batch mask inside
    # ``train_epoch`` / ``evaluate``.  Only applied to the training pool —
    # unseen-pool contrastive loss treats every stroke as contrastive.
    stroke_is_contrastive = torch.tensor(
        cfg.stroke_is_contrastive, dtype=torch.bool, device=device,
    )

    logger.info(
        f"Dataset: {run.dataset.config.length} data points | "
        f"train={cfg.training.train_size}, test={cfg.training.test_size} | "
        f"num_examples={cfg.num_examples}, temperature={cfg.temperature}, "
        f"loss_type={cfg.loss_type}, "
        f"lambda_contrastive={cfg.lambda_contrastive}, lambda_recon={cfg.lambda_recon}"
    )
    logger.info(f"Scheduler: {cfg.training.scheduler}  warmup: {cfg.training.warmup_epochs} epochs")
    logger.info(
        f"LRs — stroke_embedder={cfg.training.lr_stroke_embedder:.2e} | "
        f"image_embedder={cfg.training.lr_image_embedder:.2e} | "
        f"example_learner={cfg.training.lr_example_learner:.2e} | "
        f"renderer={cfg.training.lr_renderer:.2e}"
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
            for m in [run.stroke_embedder, run.image_embedder,
                      run.example_learner, run.renderer]
        )
        # Flat name lists as top-level config keys so categorised stroke sets
        # are at-a-glance in the WandB UI rather than buried under the nested
        # ``cfg.strokes`` list of dicts.
        wandb.config.update({
            "train_stroke_names":       [s.name for s in cfg.strokes],
            "contrastive_stroke_names": [s.name for s in cfg.strokes if not s.recon_only],
            "recon_only_stroke_names":  [s.name for s in cfg.strokes if s.recon_only],
            "unseen_stroke_names":      [s.name for s in cfg.unseen_strokes],
        })
        stroke_table = wandb.Table(
            columns=["name", "weight", "recon_only", "unseen"],
            data=[
                *[[s.name, s.weight, s.recon_only, False] for s in cfg.strokes],
                *[[s.name, s.weight, s.recon_only, True]  for s in cfg.unseen_strokes],
            ],
        )
        wandb.log({
            "model/total_params": total_params,
            "config/strokes":     stroke_table,
        }, step=0)
    else:
        wandb.init(mode="disabled")
        if cfg.wandb.disabled:
            logger.info("WandB disabled")

    def _reduce(metrics: dict[str, float]) -> dict[str, float]:
        """Average scalar metrics across all processes."""
        if accelerator.num_processes == 1:
            return metrics
        keys = list(metrics.keys())
        t = torch.tensor([metrics[k] for k in keys], device=device)
        t = accelerator.reduce(t, reduction="mean")
        return {k: t[i].item() for i, k in enumerate(keys)}

    def _run_evaluate(dataloader, apply_mask: bool = True) -> dict[str, float]:
        return _reduce(evaluate(
            run.stroke_embedder,
            run.image_embedder,
            run.example_learner,
            run.renderer,
            dataloader,
            device,
            temperature=cfg.temperature,
            lambda_contrastive=cfg.lambda_contrastive,
            lambda_recon=cfg.lambda_recon,
            loss_type=cfg.loss_type,
            stroke_is_contrastive=stroke_is_contrastive if apply_mask else None,
            recon_as_negatives=cfg.recon_as_negatives,
            variable_prefix=cfg.variable_prefix,
        ))

    def _sample_eval_views(dataset):
        """Wrap sample_eval_views with the current model bundle."""
        return sample_eval_views(
            run.stroke_embedder,
            run.image_embedder,
            run.example_learner,
            dataset,
            device,
            vis_batch_size=cfg.wandb.vis_batch_size,
        )

    # Name → recon_only lookup so sim-grid labels can be decorated with a
    # "(recon)" suffix, keeping the recon-only diagonal visually distinct
    # from contrastively-trained strokes.  Built once; cheap dict lookup.
    _recon_only_by_name = {
        s.name: s.recon_only
        for s in (*cfg.strokes, *cfg.unseen_strokes)
    }

    def _decorate(labels: list[str]) -> list[str]:
        return [f"{n} (recon)" if _recon_only_by_name.get(n) else n for n in labels]

    def _log_viz(eval_views, tag: str, step: int, cross_against=None) -> None:
        """Render sim + reconstruction grids from pre-sampled views and log to wandb.

        When ``cross_against`` is provided (another ``eval_views`` dict), the
        similarity grid becomes rectangular: rows are ``eval_views`` view A;
        columns are ``eval_views`` view B followed by ``cross_against`` view A,
        with a vertical separator between the two column groups.  Useful for
        comparing unseen-stroke geometry against training-stroke geometry.
        """
        if cfg.wandb.disabled:
            return
        import matplotlib.pyplot as plt

        if cross_against is None:
            sim, labels = embed_similarity_matrix(eval_views)
            fig_sim = similarity_grid_plotly(
                sim, _decorate(labels), title=f"sim_grid/{tag}",
            )
        else:
            sim, row_labels, col_labels, col_split = cross_pool_similarity_matrix(
                eval_views, cross_against,
            )
            fig_sim = similarity_grid_plotly(
                sim, _decorate(row_labels),
                col_labels=_decorate(col_labels),
                col_split=col_split,
                title=f"sim_grid/{tag}",
                x_label=f"view B ({tag}) | view A (train)",
            )
        # wandb auto-detects plotly figures passed directly to wandb.log;
        # this keeps the panel interactive (hover -> stroke labels) and
        # keeps per-step payload small at large K.
        wandb.log({f"sim_grid/{tag}": fig_sim}, step=step)

        fig_rec = reconstruction_grid_figure(
            run.stroke_embedder, run.renderer, run.vae, eval_views,
            title=f"reconstruction/{tag}",
        )
        wandb.log({f"reconstruction/{tag}": wandb.Image(fig_rec)}, step=step)
        plt.close(fig_rec)

    # ── Profiling short-circuit ──────────────────────────────────────────
    # Runs a single torch.profiler-wrapped training epoch (schedule: wait=5,
    # warmup=5, active=10) on ALL ranks, writes chrome trace(s) to
    # <run_dir>/profile/, prints a per-op summary on rank 0, and exits.
    if cfg.training.profile:
        from torch.profiler import (
            ProfilerActivity,
            profile,
            schedule,
            tensorboard_trace_handler,
        )

        trace_dir = run.run_dir / "profile"
        if accelerator.is_main_process:
            trace_dir.mkdir(parents=True, exist_ok=True)
        accelerator.wait_for_everyone()

        logger.info(
            f"Profiling enabled — running 1 epoch with schedule "
            f"wait=5/warmup=5/active=10, writing trace to {trace_dir}."
        )
        run.dataset.update_epoch(0)
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=5, warmup=5, active=10, repeat=1),
            on_trace_ready=tensorboard_trace_handler(str(trace_dir)),
            record_shapes=True,
            profile_memory=False,
            with_stack=False,
        ) as prof:
            train_epoch(
                run.stroke_embedder,
                run.image_embedder,
                run.example_learner,
                run.renderer,
                run.train_loader,
                run.optimizer,
                device,
                temperature=cfg.temperature,
                lambda_contrastive=cfg.lambda_contrastive,
                lambda_recon=cfg.lambda_recon,
                loss_type=cfg.loss_type,
                grad_clip=cfg.training.grad_clip,
                renderer_subsample=cfg.training.renderer_subsample,
                profiler=prof,
                stroke_is_contrastive=stroke_is_contrastive,
                recon_as_negatives=cfg.recon_as_negatives,
                variable_prefix=cfg.variable_prefix,
            )

        if accelerator.is_main_process:
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))
            logger.info(f"Profile trace written to {trace_dir}")
        wandb.finish()
        return

    # Training loop
    logger.info(f"Training for {cfg.training.epochs} epochs...")
    for epoch in range(cfg.training.epochs + 1):

        # Evaluation at epoch 0 gives an untrained baseline
        if epoch % cfg.wandb.test_interval == 0:
            test = _run_evaluate(run.test_loader)
            log_dict: dict = {f"test_{k}": v for k, v in test.items()}

            unseen = None
            if run.unseen_loader is not None:
                # Unseen pool is scored as if every stroke is contrastive —
                # its recon_only flags (if any) are meaningless for an
                # eval-only pool.
                unseen = _run_evaluate(run.unseen_loader, apply_mask=False)
                log_dict.update({f"unseen_test_{k}": v for k, v in unseen.items()})

            # Per-stroke-type eval views + cross-pool diagnostic.  Main process
            # only: sample_eval_views is deterministic (seed=0) and produces
            # identical values on every rank, so there's no need to reduce.
            train_eval_views = None
            unseen_eval_views = None
            neg_sim_vs_train: float | None = None
            if accelerator.is_main_process:
                train_eval_views = _sample_eval_views(run.dataset)
                if run.unseen_dataset is not None:
                    unseen_eval_views = _sample_eval_views(run.unseen_dataset)
                    neg_sim_vs_train = cross_pool_neg_sim(
                        unseen_eval_views, train_eval_views,
                    )
                    log_dict["unseen_test_neg_sim_vs_train"] = neg_sim_vs_train

            wandb.log(log_dict, step=epoch)

            if accelerator.is_main_process:
                _log_viz(train_eval_views, "train", epoch)
                if unseen_eval_views is not None:
                    _log_viz(
                        unseen_eval_views, "unseen", epoch,
                        cross_against=train_eval_views,
                    )

            unseen_suffix = (
                f" | unseen_loss={unseen['loss']:.6f}" if unseen is not None else ""
            )
            if neg_sim_vs_train is not None:
                unseen_suffix += f" | unseen_neg_vs_train={neg_sim_vs_train:.3f}"
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"test_loss={test['loss']:.6f} "
                f"(c={test['loss_contrastive']:.4f}, r={test['loss_recon']:.4f}) "
                f"pos/neg={test['pos_sim']:.3f}/{test['neg_sim']:.3f}"
                f"{unseen_suffix}"
            )

        if epoch >= cfg.training.epochs:
            break

        run.dataset.update_epoch(epoch)
        train = _reduce(
            train_epoch(
                run.stroke_embedder,
                run.image_embedder,
                run.example_learner,
                run.renderer,
                run.train_loader,
                run.optimizer,
                device,
                temperature=cfg.temperature,
                lambda_contrastive=cfg.lambda_contrastive,
                lambda_recon=cfg.lambda_recon,
                loss_type=cfg.loss_type,
                grad_clip=cfg.training.grad_clip,
                renderer_subsample=cfg.training.renderer_subsample,
                stroke_is_contrastive=stroke_is_contrastive,
                recon_as_negatives=cfg.recon_as_negatives,
                variable_prefix=cfg.variable_prefix,
            )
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
            wandb.log({
                **{f"train_{k}": v for k, v in train.items()},
                **lr_log,
            }, step=epoch)
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"train_loss={train['loss']:.6f} "
                f"(c={train['loss_contrastive']:.4f}, r={train['loss_recon']:.4f}) "
                f"pos/neg={train['pos_sim']:.3f}/{train['neg_sim']:.3f} | "
                f"lr_el={lr_log.get('lr/example_learner', lr_log.get('lr')):.2e}"
            )

    # Final evaluation and checkpoint
    final = _run_evaluate(run.test_loader)
    final_log: dict = {f"model/final_test_{k}": v for k, v in final.items()}

    final_unseen = None
    if run.unseen_loader is not None:
        final_unseen = _run_evaluate(run.unseen_loader, apply_mask=False)
        final_log.update({f"model/final_unseen_test_{k}": v for k, v in final_unseen.items()})
        if accelerator.is_main_process:
            final_train_views  = _sample_eval_views(run.dataset)
            final_unseen_views = _sample_eval_views(run.unseen_dataset)
            final_log["model/final_unseen_test_neg_sim_vs_train"] = cross_pool_neg_sim(
                final_unseen_views, final_train_views,
            )

    wandb.log(final_log, step=cfg.training.epochs)
    if final_unseen is not None:
        logger.info(f"Final unseen test loss: {final_unseen['loss']:.6f}")
    logger.info(
        f"Final test loss={final['loss']:.6f} "
        f"(c={final['loss_contrastive']:.4f}, r={final['loss_recon']:.4f})"
    )

    # Checkpoint — filesystem write, main process only.
    if accelerator.is_main_process:
        # Unwrap DDP/compile wrappers before saving.
        run.stroke_embedder = accelerator.unwrap_model(run.stroke_embedder, keep_torch_compile=False)
        run.image_embedder  = accelerator.unwrap_model(run.image_embedder,  keep_torch_compile=False)
        run.example_learner = accelerator.unwrap_model(run.example_learner, keep_torch_compile=False)
        run.renderer        = accelerator.unwrap_model(run.renderer,        keep_torch_compile=False)
        run.save_checkpoint(epoch=cfg.training.epochs, test_loss=final["loss"])
        logger.info(
            f"Models saved to {run.run_dir}/final/"
            f"{{stroke_embedder,image_embedder,example_learner,stroke_renderer}}/"
        )

    wandb.finish()
    logger.info(f"Done. All outputs at: {run.run_dir}")


if __name__ == "__main__":
    main()
