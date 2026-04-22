"""ContrastiveRun — initialised state container for a contrastive pre-training run.

Construction:
    ContrastiveRun.new(cfg, device, run_dir, logger=None)
        Start a fresh run: load datasets, build all four models (stroke
        embedder, image embedder, example learner, renderer), set up
        optimizer, scheduler, and persist config.

    ContrastiveRun.from_checkpoint(run_dir, checkpoint_name="final",
                                   device=None, logger=None)
        Reload a saved run in full: datasets, all four models, optimizer and
        scheduler recreated from the saved config.

    ContrastiveRun.load_checkpoint(run_dir, checkpoint_name="final", device=None)
        Load the four trained models only (no dataset, optimizer, logging).
        Returns (stroke_embedder, image_embedder, example_learner, renderer).
        Intended for downstream tasks such as example_learning_v2 that want
        to initialise from a contrastive pre-training checkpoint.

Instance methods:
    run.save_checkpoint(epoch, test_loss, name="final")
        Save all four models under run_dir/name/.
"""
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from src.example_learning_v2.model import ExampleLearner
from src.stroke_rendering_v2.model import StrokeRenderer
from src.strokes_v2 import load_autoencoder
from src.strokes_v2.image_embedder import ImageEmbedder
from src.strokes_v2.stroke_embedder import StrokeEmbedder

from .config import ContrastiveConfig
from .dataset import ContrastiveDataset
from .setup import (
    make_optimizer_scheduler,
    setup_datasets,
    setup_models,
    setup_unseen_loader,
)

_NULL_LOGGER = logging.getLogger("example_contrastive.null")
_NULL_LOGGER.addHandler(logging.NullHandler())
_NULL_LOGGER.propagate = False


@dataclass
class ContrastiveRun:
    """Container of fully-initialised state for a contrastive pre-training run.

    All attributes are public; pass them directly to the free functions in
    setup.py (train_epoch, evaluate, save_checkpoint, …).
    """

    cfg: ContrastiveConfig
    device: torch.device
    run_dir: Path

    # Dataset + loaders
    dataset: ContrastiveDataset
    train_loader: DataLoader
    test_loader: DataLoader
    unseen_dataset: ContrastiveDataset | None
    unseen_loader: DataLoader | None

    # Models (four total)
    stroke_embedder: StrokeEmbedder
    image_embedder: ImageEmbedder
    example_learner: ExampleLearner
    renderer: StrokeRenderer

    # VAE for decoding latent outputs during visualisation
    vae: Any

    # Training state
    optimizer: torch.optim.Optimizer
    scheduler: Any   # LRScheduler or None

    logger: logging.Logger

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def setup_logging(cls, run_dir: Path) -> logging.Logger:
        """Configure file + stream logging for a run directory."""
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        logger = logging.getLogger(f"example_contrastive.{run_dir.name}")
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
    def setup_run_dir(
        cls,
        name: str = "",
        root: str | Path = "runs/example_contrastive",
    ) -> Path:
        """Create and return a timestamped run directory under ``root``.

        Layout:
            <root>/YYYY-MM-DD/HH-MM-SS_<name>/

        Override ``root`` (typically from ``cfg.run_dir_root``) to redirect
        preflight / smoke runs to a scratch location.
        """
        now = datetime.now()
        date_dir = Path(root) / now.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        label = name if name else "untitled"
        run_dir = date_dir / f"{now.strftime('%H-%M-%S')}_{label}"
        run_dir.mkdir()
        return run_dir

    @classmethod
    def new(
        cls,
        cfg: ContrastiveConfig,
        device: torch.device,
        run_dir: Path,
        logger: logging.Logger | None = None,
        batch_size: int | None = None,
        seed_hash: int | None = None,
    ) -> "ContrastiveRun":
        """Start a fresh run from a config.

        run_dir must already exist — create it with setup_run_dir() and
        call setup_logging(run_dir) before constructing the run.

        seed_hash should be set to accelerator.process_index in multi-GPU
        runs so each process generates distinct dataset samples.
        """
        log = logger or _NULL_LOGGER
        log.info(f"Run directory: {run_dir}")
        return cls._init(cfg, device, run_dir, log, batch_size=batch_size, seed_hash=seed_hash)

    @classmethod
    def from_checkpoint(
        cls,
        run_dir: Path,
        checkpoint_name: str = "final",
        device: torch.device | None = None,
        logger: logging.Logger | None = None,
    ) -> "ContrastiveRun":
        """Reload a saved run from its run directory.

        Reconstructs datasets, all three models, optimizer, and scheduler
        from the saved config so the run can be used for re-evaluation or
        resumed training.
        """
        run_dir = Path(run_dir)
        device  = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log     = logger or _NULL_LOGGER

        with open(run_dir / "config.yaml") as f:
            raw = yaml.safe_load(f)
        cfg = ContrastiveConfig(**raw)

        stroke_embedder, image_embedder, example_learner, renderer = cls.load_checkpoint(
            run_dir, checkpoint_name, device
        )
        dataset, train_loader, test_loader = setup_datasets(cfg, log, device)
        unseen_dataset, unseen_loader = setup_unseen_loader(cfg, log, device)
        vae = _load_vae(cfg, device, log)
        optimizer, scheduler = make_optimizer_scheduler(
            cfg, stroke_embedder, image_embedder, example_learner, renderer
        )

        return cls(
            cfg=cfg,
            device=device,
            run_dir=run_dir,
            dataset=dataset,
            train_loader=train_loader,
            test_loader=test_loader,
            unseen_dataset=unseen_dataset,
            unseen_loader=unseen_loader,
            stroke_embedder=stroke_embedder,
            image_embedder=image_embedder,
            example_learner=example_learner,
            renderer=renderer,
            vae=vae,
            optimizer=optimizer,
            scheduler=scheduler,
            logger=log,
        )

    @classmethod
    def load_checkpoint(
        cls,
        run_dir: Path,
        checkpoint_name: str = "final",
        device: torch.device | None = None,
    ) -> tuple[StrokeEmbedder, ImageEmbedder, ExampleLearner, StrokeRenderer]:
        """Load the four trained models from a checkpoint directory.

        Does not construct a run object — no dataset, optimizer, or logging.
        Intended for downstream tasks (e.g. example_learning_v2) that want to
        initialise from a contrastive pre-training checkpoint.

        Returns:
            (stroke_embedder, image_embedder, example_learner, renderer)
            — all in eval mode on the requested device.
        """
        device   = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_dir = Path(run_dir) / checkpoint_name

        stroke_embedder = StrokeEmbedder.load(ckpt_dir / "stroke_embedder", device=device)
        image_embedder  = ImageEmbedder.load(ckpt_dir / "image_embedder",   device=device)
        example_learner = ExampleLearner.load(ckpt_dir / "example_learner", device=device)
        renderer        = StrokeRenderer.load(ckpt_dir / "stroke_renderer", device=device)

        return stroke_embedder, image_embedder, example_learner, renderer

    def save_checkpoint(
        self,
        epoch: int,
        test_loss: float,
        name: str = "final",
    ) -> None:
        """Save all four models under run_dir/name/.

        Creates:
            run_dir/name/checkpoint.yaml  — run metadata
            run_dir/name/stroke_embedder/ — config.yaml + weights.pt
            run_dir/name/image_embedder/  — config.yaml + weights.pt
            run_dir/name/example_learner/ — config.yaml + weights.pt
            run_dir/name/stroke_renderer/ — config.yaml + weights.pt
        """
        ckpt_dir = self.run_dir / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        with open(ckpt_dir / "checkpoint.yaml", "w") as f:
            yaml.dump(
                {"epoch": epoch, "test_loss": test_loss, "config": self.cfg.model_dump()},
                f,
            )

        self.stroke_embedder.save(ckpt_dir / "stroke_embedder")
        self.image_embedder.save(ckpt_dir / "image_embedder")
        self.example_learner.save(ckpt_dir / "example_learner")
        self.renderer.save(ckpt_dir / "stroke_renderer")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @classmethod
    def _init(
        cls,
        cfg: ContrastiveConfig,
        device: torch.device,
        run_dir: Path,
        log: logging.Logger,
        batch_size: int | None = None,
        seed_hash: int | None = None,
    ) -> "ContrastiveRun":
        """Shared construction body used by new()."""
        dataset, train_loader, test_loader = setup_datasets(cfg, log, device, batch_size=batch_size, seed_hash=seed_hash)
        unseen_dataset, unseen_loader = setup_unseen_loader(cfg, log, device, batch_size=batch_size)

        stroke_embedder, image_embedder, example_learner, renderer = setup_models(
            cfg, dataset.config.variant_datasets, log, device
        )

        vae = _load_vae(cfg, device, log)

        optimizer, scheduler = make_optimizer_scheduler(
            cfg, stroke_embedder, image_embedder, example_learner, renderer
        )

        return cls(
            cfg=cfg,
            device=device,
            run_dir=run_dir,
            dataset=dataset,
            train_loader=train_loader,
            test_loader=test_loader,
            unseen_dataset=unseen_dataset,
            unseen_loader=unseen_loader,
            stroke_embedder=stroke_embedder,
            image_embedder=image_embedder,
            example_learner=example_learner,
            renderer=renderer,
            vae=vae,
            optimizer=optimizer,
            scheduler=scheduler,
            logger=log,
        )


def _load_vae(
    cfg: ContrastiveConfig,
    device: torch.device,
    log: logging.Logger,
) -> Any:
    log.info(f"Loading VAE '{cfg.vae_model_id}' for visualisation decoding...")
    vae = load_autoencoder(cfg.vae_model_id).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    log.info("VAE loaded.")
    return vae
