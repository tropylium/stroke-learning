"""StrokeRenderingV2Run — initialised state container for a stroke rendering run.

Construction:
    StrokeRenderingV2Run.new(cfg, device, logger=None)
        Start a fresh run: creates the run directory, loads the dataset, builds
        models, optimizer, scheduler, etc.

    StrokeRenderingV2Run.from_checkpoint(run_dir, checkpoint_name="final",
                                         device=None, logger=None)
        Reload a saved run in full: dataset, models, optimizer/scheduler
        recreated from the saved config.  Useful for re-evaluation or resuming
        training.
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.strokes_v2 import load_autoencoder
from src.strokes_v2.augment import Augment
from src.strokes_v2.stroke_dataset import StrokeDataset
from src.strokes_v2.stroke_embedder import StrokeEmbedder

from .config import StrokeRenderingV2Config
from .model import StrokeRenderer
from .setup import (
    evaluate_all,
    get_loss_fn,
    setup_augment,
    setup_dataset,
    setup_models,
)

# Shared no-op logger — used when the caller does not supply one.
_NULL_LOGGER = logging.getLogger("stroke_rendering_v2.null")
_NULL_LOGGER.addHandler(logging.NullHandler())
_NULL_LOGGER.propagate = False


@dataclass
class StrokeRenderingV2Run:
    """Container of fully-initialised state for a stroke rendering run.

    All attributes are public; callers pass them directly to the free functions
    in setup.py (train_epoch, evaluate, evaluate_all, save_checkpoint, …).
    """

    cfg: StrokeRenderingV2Config
    device: torch.device
    run_dir: Path

    # Dataset + loaders
    dataset: StrokeDataset
    train_loader: DataLoader
    test_loader: DataLoader

    # Models
    embedder: StrokeEmbedder
    renderer: StrokeRenderer
    augment: Augment | None

    # VAE (None unless output_space="latent")
    vae: Any

    # Training state
    optimizer: torch.optim.Optimizer
    scheduler: Any  # LRScheduler | None
    loss_fn: Callable

    logger: logging.Logger

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def setup_logging(cls, run_dir: Path) -> logging.Logger:
        """Configure file + stream logging for a run directory.

        Returns a Logger that writes to both <run_dir>/training.log and stdout.
        """
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        logger = logging.getLogger(f"stroke_rendering_v2.{run_dir.name}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fh = logging.FileHandler(run_dir / "training.log")
        fh.setFormatter(formatter)
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)
        return logger

    @classmethod
    def setup_run_dir(cls, name: str = "") -> Path:
        """Create and return a timestamped run directory under runs/stroke_rendering/.

        Directory structure: runs/stroke_rendering/<date>/<time>_<name>/

        Args:
            name: Optional run label appended to the time component.

        Returns:
            The newly created run directory path.
        """
        now = datetime.now()
        date_dir = Path("runs") / "stroke_rendering" / now.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        label = name if name else "untitled"
        run_dir = date_dir / f"{now.strftime('%H-%M-%S')}_{label}"
        run_dir.mkdir()
        return run_dir

    @classmethod
    def new(
        cls,
        cfg: StrokeRenderingV2Config,
        device: torch.device,
        run_dir: Path,
        logger: logging.Logger | None = None,
    ) -> "StrokeRenderingV2Run":
        """Start a fresh run from a config.

        run_dir must already exist (create it with setup_run_dir() and
        optionally call setup_logging(run_dir) before constructing the run).
        """
        log = logger or _NULL_LOGGER
        log.info(f"Run directory: {run_dir}")
        return cls._init(cfg, device, run_dir, log)

    @classmethod
    def from_checkpoint(
        cls,
        run_dir: Path,
        checkpoint_name: str = "final",
        device: torch.device | None = None,
        logger: logging.Logger | None = None,
    ) -> "StrokeRenderingV2Run":
        """Reload a saved run from its run directory.

        Reconstructs dataset, models, optimizer, and scheduler from the saved
        config so the run can be used for re-evaluation or resumed training.
        """
        run_dir = Path(run_dir)
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log = logger or _NULL_LOGGER

        with open(run_dir / "config.yaml") as f:
            raw = yaml.safe_load(f)
        cfg = StrokeRenderingV2Config(**raw)

        embedder, renderer = cls.load_checkpoint(run_dir, checkpoint_name, device)
        augment = setup_augment(embedder, log)

        dataset = setup_dataset(
            cfg.stroke_dataset, cfg.stroke_name, log,
            device=device, output_space=cfg.output_space,
        )
        train_loader, test_loader = cls._make_loaders(cfg, dataset)

        vae = cls._maybe_load_vae(cfg, device, log)
        optimizer, scheduler = cls._make_optimizer_scheduler(cfg, embedder, renderer)
        loss_fn = get_loss_fn(cfg.training.loss)

        return cls(
            cfg=cfg,
            device=device,
            run_dir=run_dir,
            dataset=dataset,
            train_loader=train_loader,
            test_loader=test_loader,
            embedder=embedder,
            renderer=renderer,
            augment=augment,
            vae=vae,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            logger=log,
        )

    # ------------------------------------------------------------------
    # Private helpers shared by new() and from_checkpoint()
    # ------------------------------------------------------------------

    @classmethod
    def _init(
        cls,
        cfg: StrokeRenderingV2Config,
        device: torch.device,
        run_dir: Path,
        log: logging.Logger,
    ) -> "StrokeRenderingV2Run":
        """Shared construction body used by new()."""
        dataset = setup_dataset(
            cfg.stroke_dataset, cfg.stroke_name, log,
            device=device, output_space=cfg.output_space,
        )
        # Enrich config with full dataset metadata for reproducibility
        cfg = cfg.model_copy(update={"stroke_dataset": dataset.config.to_dict()})

        train_loader, test_loader = cls._make_loaders(cfg, dataset)

        embedder, renderer = setup_models(
            cfg.stroke_embedder, cfg.stroke_renderer, dataset, log,
            output_space=cfg.output_space,
        )
        augment = setup_augment(embedder, log)
        embedder = embedder.to(device)
        renderer = renderer.to(device)

        vae = cls._maybe_load_vae(cfg, device, log)
        optimizer, scheduler = cls._make_optimizer_scheduler(cfg, embedder, renderer)
        loss_fn = get_loss_fn(cfg.training.loss)

        # Persist config now so it's available even if training crashes
        with open(run_dir / "config.yaml", "w") as f:
            yaml.dump(cfg.model_dump(), f)
        log.info(f"Config saved to {run_dir / 'config.yaml'}")

        return cls(
            cfg=cfg,
            device=device,
            run_dir=run_dir,
            dataset=dataset,
            train_loader=train_loader,
            test_loader=test_loader,
            embedder=embedder,
            renderer=renderer,
            augment=augment,
            vae=vae,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            logger=log,
        )

    @staticmethod
    def _make_loaders(
        cfg: StrokeRenderingV2Config,
        dataset: StrokeDataset,
    ) -> tuple[DataLoader, DataLoader]:
        train_dataset = Subset(dataset, range(cfg.training.train_size))
        test_dataset = Subset(
            dataset,
            range(cfg.training.train_size, cfg.training.train_size + cfg.training.test_size),
        )
        train_loader = DataLoader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=cfg.training.batch_size)
        return train_loader, test_loader

    @staticmethod
    def _maybe_load_vae(
        cfg: StrokeRenderingV2Config,
        device: torch.device,
        log: logging.Logger,
    ) -> Any:
        if cfg.output_space != "latent":
            return None
        log.info(f"Loading VAE '{cfg.vae_model_id}' for visualisation decoding...")
        vae = load_autoencoder(cfg.vae_model_id).to(device)
        log.info("VAE loaded.")
        return vae

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    @classmethod
    def load_checkpoint(
        cls,
        run_dir: Path,
        checkpoint_name: str = "final",
        device: torch.device | None = None,
    ) -> tuple[StrokeEmbedder, StrokeRenderer]:
        """Load embedder and renderer from a checkpoint directory.

        Returns:
            (embedder, renderer) — both in eval mode on the requested device.
        """
        device = device or torch.device("cpu")
        ckpt_dir = Path(run_dir) / checkpoint_name
        embedder = StrokeEmbedder.load(ckpt_dir / "stroke_embedder", device=device)
        renderer = StrokeRenderer.load(ckpt_dir / "stroke_renderer", device=device)
        return embedder, renderer

    def save_checkpoint(
        self,
        epoch: int,
        test_loss: float,
        name: str = "final",
    ) -> None:
        """Save a checkpoint under self.run_dir/{name}/.

        Layout:
            run_dir/
              {name}/
                checkpoint.yaml          ← {epoch, test_loss}
                stroke_embedder/
                  config.yaml
                  weights.pt
                stroke_renderer/
                  config.yaml
                  weights.pt
        """
        ckpt_dir = self.run_dir / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with open(ckpt_dir / "checkpoint.yaml", "w") as f:
            yaml.dump({"epoch": epoch, "test_loss": test_loss}, f)
        self.embedder.save(ckpt_dir / "stroke_embedder")
        self.renderer.save(ckpt_dir / "stroke_renderer")
        self.logger.info(f"Checkpoint saved to {ckpt_dir}")

    @staticmethod
    def _make_optimizer_scheduler(
        cfg: StrokeRenderingV2Config,
        embedder: StrokeEmbedder,
        renderer: StrokeRenderer,
    ) -> tuple[torch.optim.Optimizer, Any]:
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
        return optimizer, scheduler
