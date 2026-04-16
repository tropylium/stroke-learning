"""ExampleLearningV2Run — initialised state container for an example learning run.

Construction:
    ExampleLearningV2Run.new(cfg, device, run_dir, logger=None)
        Start a fresh run: load datasets, load pretrained stroke models, build
        fresh image embedder + example learner + conditioned renderer, set up
        optimizer, scheduler, and persist config.

    ExampleLearningV2Run.from_checkpoint(run_dir, checkpoint_name="final",
                                         device=None, logger=None)
        Reload a saved run in full: datasets, all four models, optimizer and
        scheduler recreated from the saved config.

    ExampleLearningV2Run.load_models(run_dir, checkpoint_name="final", device=None)
        Load the four trained models only (no dataset, optimizer, logging).
        Returns (stroke_embedder, image_embedder, example_learner, renderer).
"""
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from src.strokes_v2 import load_autoencoder
from src.strokes_v2.image_embedder import ImageEmbedder
from src.strokes_v2.stroke_embedder import StrokeEmbedder

from .config import ExampleLearningV2Config
from .dataset import ExampleLearningV2Dataset
from .model import ExampleLearner
from .setup import (
    load_checkpoint,
    load_pretrained_stroke_models,
    make_optimizer_scheduler,
    save_checkpoint,
    setup_datasets,
    setup_new_models,
    setup_stroke_models_from_scratch,
    setup_unseen_loader,
)
from src.stroke_rendering_v2.model import StrokeRenderer

_NULL_LOGGER = logging.getLogger("example_learning_v2.null")
_NULL_LOGGER.addHandler(logging.NullHandler())
_NULL_LOGGER.propagate = False


@dataclass
class ExampleLearningV2Run:
    """Container of fully-initialised state for an example learning v2 run.

    All attributes are public; pass them directly to the free functions in
    setup.py (train_epoch, evaluate, save_checkpoint, …).
    """

    cfg: ExampleLearningV2Config
    device: torch.device
    run_dir: Path

    # Dataset + loaders
    dataset: ExampleLearningV2Dataset
    train_loader: DataLoader
    test_loader: DataLoader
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
        logger = logging.getLogger(f"example_learning_v2.{run_dir.name}")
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
        """Create and return a timestamped run directory under runs/example_learning_v2/."""
        now = datetime.now()
        date_dir = Path("runs") / "example_learning_v2" / now.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        label = name if name else "untitled"
        run_dir = date_dir / f"{now.strftime('%H-%M-%S')}_{label}"
        run_dir.mkdir()
        return run_dir

    @classmethod
    def new(
        cls,
        cfg: ExampleLearningV2Config,
        device: torch.device,
        run_dir: Path,
        logger: logging.Logger | None = None,
    ) -> "ExampleLearningV2Run":
        """Start a fresh run from a config.

        run_dir must already exist — create it with setup_run_dir() and
        call setup_logging(run_dir) before constructing the run.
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
    ) -> "ExampleLearningV2Run":
        """Reload a saved run from its run directory.

        Reconstructs datasets, all four models, optimizer, and scheduler
        from the saved config so the run can be used for re-evaluation or
        resumed training.
        """
        run_dir = Path(run_dir)
        device  = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log     = logger or _NULL_LOGGER

        with open(run_dir / "config.yaml") as f:
            raw = yaml.safe_load(f)
        cfg = ExampleLearningV2Config(**raw)

        stroke_embedder, image_embedder, example_learner, renderer = load_checkpoint(
            run_dir, checkpoint_name, device
        )
        dataset, train_loader, test_loader = setup_datasets(cfg, log, device)
        unseen_loader = setup_unseen_loader(cfg, log, device)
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
    def load_models(
        cls,
        run_dir: Path,
        checkpoint_name: str = "final",
        device: torch.device | None = None,
    ) -> tuple[StrokeEmbedder, ImageEmbedder, ExampleLearner, StrokeRenderer]:
        """Load all four trained models from a checkpoint.

        Does not construct a run object — no dataset, optimizer, or logging.
        Intended for downstream tasks that only need the trained weights.

        Returns:
            (stroke_embedder, image_embedder, example_learner, renderer)
            — all in eval mode on the requested device.
        """
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return load_checkpoint(Path(run_dir), checkpoint_name, device)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @classmethod
    def _init(
        cls,
        cfg: ExampleLearningV2Config,
        device: torch.device,
        run_dir: Path,
        log: logging.Logger,
    ) -> "ExampleLearningV2Run":
        """Shared construction body used by new()."""
        dataset, train_loader, test_loader = setup_datasets(cfg, log, device)
        unseen_loader = setup_unseen_loader(cfg, log, device)

        if cfg.from_scratch:
            log.info("Training from scratch — building all stroke models from config.")
            # Pass the stroke datasets so the builder can infer num_stroke_params /
            # image_size without requiring them in the user-facing config dicts.
            stroke_embedder, image_embedder, example_learner, renderer = (
                setup_stroke_models_from_scratch(
                    cfg, dataset.config.stroke_datasets, log, device
                )
            )
        else:
            log.info(
                f"Loading pretrained stroke models from "
                f"'{cfg.pretrained_stroke_rendering_run_dir}'."
            )
            stroke_embedder, pretrained_renderer = load_pretrained_stroke_models(cfg, device, log)
            stroke_embedder = stroke_embedder.to(device)

            image_embedder, example_learner, renderer = setup_new_models(
                cfg, pretrained_renderer, log, device, stroke_embedder,
                dataset.config.stroke_datasets,
            )

        vae = _load_vae(cfg, device, log)
        optimizer, scheduler = make_optimizer_scheduler(
            cfg, stroke_embedder, image_embedder, example_learner, renderer
        )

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
    cfg: ExampleLearningV2Config,
    device: torch.device,
    log: logging.Logger,
) -> Any:
    log.info(f"Loading VAE '{cfg.vae_model_id}' for visualisation decoding...")
    vae = load_autoencoder(cfg.vae_model_id).to(device)
    log.info("VAE loaded.")
    return vae
