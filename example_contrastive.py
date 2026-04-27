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
from src.example_contrastive.dataset import ContrastiveDataset
from src.example_contrastive.run import ContrastiveRun
from src.example_contrastive.setup import (
    cross_pool_neg_sim,
    cross_pool_similarity_matrix,
    embed_similarity_matrix,
    evaluate,
    per_dataset_recon_diagnostics,
    reconstruction_grid_by_rank_figure,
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

    logger.info(
        f"Dataset: {run.dataset.config.length} data points | "
        f"train={cfg.training.train_size}, test={cfg.training.test_size} | "
        f"num_examples={cfg.num_examples}, temperature={cfg.temperature}, "
        f"loss_type={cfg.loss_type}, "
        f"lambda_contrastive={cfg.lambda_contrastive}, lambda_recon={cfg.lambda_recon}"
    )

    # stroke_idx in each batch is a group_id (variant-level), so the mask must
    # cover every variant, repeating each entry's flag across all its variants.
    _entry_flags = cfg.stroke_is_contrastive  # one bool per entry
    _per_group: list[bool] = []
    for ei, ds in enumerate(run.dataset.config.stroke_datasets):
        _per_group.extend([_entry_flags[ei]] * ds.config.num_variants)
    stroke_is_contrastive = torch.tensor(_per_group, dtype=torch.bool, device=device)
    if not stroke_is_contrastive.all():
        recon_only_names = [s.name for s in cfg.strokes if s.recon_only]
        logger.info(f"recon_only strokes ({len(recon_only_names)}): {recon_only_names}")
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
        # Flat pipeline-spec lists as top-level config keys so train / unseen
        # catalogues are at-a-glance in the WandB UI rather than buried
        # under nested dicts.
        wandb.config.update({
            "train_stroke_names":  [s.name for s in cfg.strokes],
            "unseen_stroke_names": [s.name for s in cfg.unseen_strokes],
        })
        stroke_table = wandb.Table(
            columns=["name", "weight", "unseen"],
            data=[
                *[[s.name, s.weight, False] for s in cfg.strokes],
                *[[s.name, s.weight, True]  for s in cfg.unseen_strokes],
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

    def _run_evaluate(
        dataloader,
        return_per_item: bool = False,
        contrastive_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
        """Run evaluate() and reduce scalars across ranks.

        When ``return_per_item=True`` also gathers the per-item tensors
        across ranks so downstream diagnostics (quantiles, per-dataset
        breakdown, rank-based viz) see the full eval set.  Gathered
        tensors are returned on CPU to bound GPU memory.
        """
        out = evaluate(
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
            stroke_is_contrastive=contrastive_mask,
            recon_as_negatives=cfg.recon_as_negatives,
            variable_prefix=True,  # always on at eval to surface per-k recon metrics
            return_per_item=return_per_item,
        )
        if return_per_item:
            scalars, per_item = out
            # per_item_recon / per_item_group_id: gather across all ranks so
            # per-dataset statistics are accurate over the full test set.
            # Large latent/param tensors: keep rank-local on CPU to avoid the
            # rank-0 GPU memory spike from centralising them.
            # _local variants are stored alongside so reconstruction_grid_by_rank_figure
            # can index into va_latents (rank-local) with consistent indices.
            _vis_keys = {"va_latents", "vb_latents", "va_params", "vb_params"}
            gathered = {}
            for k, v in per_item.items():
                if k in _vis_keys:
                    gathered[k] = v  # rank-local CPU
                else:
                    gathered[f"{k}_local"] = v.cpu()  # rank-local, for vis indexing
                    gathered[k] = accelerator.gather_for_metrics(
                        v.to(device)
                    ).detach().cpu()
            return _reduce(scalars), gathered
        return _reduce(out), {}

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

    # Per-dataset recon tables — one row per dataset per eval, logged fresh
    # each step.  Weave concats across history via
    def _log_per_dataset(
        dataset: ContrastiveDataset,
        per_item: dict[str, torch.Tensor],
        tag: str,  # "test" or "unseen"
        step: int,
    ) -> dict[str, float]:
        """Log per-dataset recon scalars for this eval; return distributional globals."""
        global_metrics, rows = per_dataset_recon_diagnostics(
            dataset,
            per_item["per_item_recon"],
            per_item["per_item_group_id"],
        )
        section = "datasets-unseen" if tag == "unseen" else "datasets"
        scalars = {
            f"{section}/{r['dataset']}/recon_median": r["loss_recon_median"]
            for r in rows
        }
        wandb.log(scalars, step=step)
        return global_metrics

    def _log_rank_figure(
        dataset: ContrastiveDataset,
        per_item: dict[str, torch.Tensor],
        tag: str,
        step: int,
    ) -> None:
        import matplotlib.pyplot as plt
        # Use rank-local recon/group_id so indices align with rank-local latents.
        vis_items = {
            **per_item,
            "per_item_recon":    per_item["per_item_recon_local"],
            "per_item_group_id": per_item["per_item_group_id_local"],
        }
        fig = reconstruction_grid_by_rank_figure(
            run.stroke_embedder,
            run.image_embedder,
            run.example_learner,
            run.renderer,
            run.vae,
            dataset,
            vis_items,
            device,
            k_per_rank=cfg.wandb.vis_batch_size or 3,
            # Resample "random" per-epoch so the middle rows vary across epochs
            # even when best/worst items are stable.
            random_seed=step,
            title=f"reconstruction_by_rank/{tag}",
        )
        wandb.log({f"reconstruction_by_rank/{tag}": wandb.Image(fig)}, step=step)
        plt.close(fig)

    def _log_viz(eval_views, tag: str, step: int, cross_against=None) -> None:
        """Render sim + reconstruction grids from pre-sampled views and log to wandb.

        When ``cross_against`` is provided (another ``eval_views`` dict), the
        similarity grid becomes rectangular: rows are ``eval_views`` view A;
        columns are ``eval_views`` view B followed by ``cross_against`` view A,
        with a vertical separator between the two column groups.
        """
        if cfg.wandb.disabled:
            return
        import matplotlib.pyplot as plt

        if cross_against is None:
            sim, labels = embed_similarity_matrix(eval_views)
            fig_sim = similarity_grid_plotly(
                sim, labels, title=f"sim_grid/{tag}",
            )
        else:
            sim, row_labels, col_labels, col_split = cross_pool_similarity_matrix(
                eval_views, cross_against,
            )
            fig_sim = similarity_grid_plotly(
                sim, row_labels,
                col_labels=col_labels,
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

        # Evaluation at epoch 0 gives an untrained baseline; the final
        # epoch is always evaluated so we don't need a redundant
        # post-loop eval pass (which also caused duplicate rank-figure
        # images on wandb when ``epochs`` was a multiple of
        # ``test_interval``).
        if epoch % cfg.wandb.test_interval == 0 or epoch == cfg.training.epochs:
            test, test_items = _run_evaluate(run.test_loader, return_per_item=True, contrastive_mask=stroke_is_contrastive)
            log_dict: dict = {f"test/{k}": v for k, v in test.items()}

            unseen = None
            unseen_items: dict[str, torch.Tensor] = {}
            if run.unseen_loader is not None:
                unseen, unseen_items = _run_evaluate(
                    run.unseen_loader, return_per_item=True,
                )
                log_dict.update({f"unseen/{k}": v for k, v in unseen.items()})

            # Per-stroke-type eval views + cross-pool diagnostic.  Main process
            # only: sample_eval_views is deterministic (seed=0) and produces
            # identical values on every rank, so there's no need to reduce.
            train_eval_views = None
            unseen_eval_views = None
            neg_sim_vs_train: float | None = None
            if accelerator.is_main_process:
                # Per-dataset recon table + distributional globals (median / p25 / p75).
                test_globals = _log_per_dataset(
                    run.test_loader.dataset, test_items, "test", epoch,
                )
                log_dict.update({f"test/{k}": v for k, v in test_globals.items()})
                if run.unseen_loader is not None:
                    unseen_globals = _log_per_dataset(
                        run.unseen_loader.dataset, unseen_items, "unseen", epoch,
                    )
                    log_dict.update(
                        {f"unseen/{k}": v for k, v in unseen_globals.items()}
                    )

                train_eval_views = _sample_eval_views(run.dataset)
                if run.unseen_dataset is not None:
                    unseen_eval_views = _sample_eval_views(run.unseen_dataset)
                    neg_sim_vs_train = cross_pool_neg_sim(
                        unseen_eval_views, train_eval_views,
                    )
                    log_dict["unseen/neg_sim_vs_train"] = neg_sim_vs_train

                wandb.log(log_dict, step=epoch)

                _log_viz(train_eval_views, "train", epoch)
                _log_rank_figure(run.test_loader.dataset, test_items, "test", epoch)
                if unseen_eval_views is not None:
                    _log_viz(
                        unseen_eval_views, "unseen", epoch,
                        cross_against=train_eval_views,
                    )
                    _log_rank_figure(
                        run.unseen_loader.dataset, unseen_items, "unseen", epoch,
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

        if (
            accelerator.is_main_process
            and epoch > 0
            and epoch < cfg.training.epochs
            and epoch % cfg.training.checkpoint_interval == 0
        ):
            _orig = (run.stroke_embedder, run.image_embedder, run.example_learner, run.renderer)
            run.stroke_embedder = accelerator.unwrap_model(run.stroke_embedder, keep_torch_compile=False)
            run.image_embedder  = accelerator.unwrap_model(run.image_embedder,  keep_torch_compile=False)
            run.example_learner = accelerator.unwrap_model(run.example_learner, keep_torch_compile=False)
            run.renderer        = accelerator.unwrap_model(run.renderer,        keep_torch_compile=False)
            run.save_checkpoint(epoch=epoch, test_loss=test["loss"], name=f"epoch_{epoch:05d}")
            run.stroke_embedder, run.image_embedder, run.example_learner, run.renderer = _orig
            logger.info(f"Checkpoint saved: {run.run_dir}/epoch_{epoch:05d}/")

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
            if accelerator.is_main_process:
                wandb.log({
                    **{f"train/{k}": v for k, v in train.items()},
                    **lr_log,
                }, step=epoch)
            logger.info(
                f"Epoch {epoch}/{cfg.training.epochs} | "
                f"train_loss={train['loss']:.6f} "
                f"(c={train['loss_contrastive']:.4f}, r={train['loss_recon']:.4f}) "
                f"pos/neg={train['pos_sim']:.3f}/{train['neg_sim']:.3f} | "
                f"lr_el={lr_log.get('lr/example_learner', lr_log.get('lr')):.2e}"
            )

    # Checkpoint — filesystem write, main process only.  Final-epoch
    # evaluation and wandb logging already happened inside the loop
    # above; ``test`` is the most recent eval scalar dict and is
    # guaranteed to be set (epoch 0 always enters the eval branch).
    if accelerator.is_main_process:
        # Unwrap DDP/compile wrappers before saving.
        run.stroke_embedder = accelerator.unwrap_model(run.stroke_embedder, keep_torch_compile=False)
        run.image_embedder  = accelerator.unwrap_model(run.image_embedder,  keep_torch_compile=False)
        run.example_learner = accelerator.unwrap_model(run.example_learner, keep_torch_compile=False)
        run.renderer        = accelerator.unwrap_model(run.renderer,        keep_torch_compile=False)
        run.save_checkpoint(epoch=cfg.training.epochs, test_loss=test["loss"])
        logger.info(
            f"Models saved to {run.run_dir}/final/"
            f"{{stroke_embedder,image_embedder,example_learner,stroke_renderer}}/"
        )

    wandb.finish()
    logger.info(f"Done. All outputs at: {run.run_dir}")


if __name__ == "__main__":
    main()
