import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
import yaml
from torch.utils.data import DataLoader

import wandb
# Importing from src.example_learning_v2 runs its __init__, which imports
# models/__init__ and thereby registers PoolingTransformer (and any future learners).
from src.example_learning_v2 import (
    ExampleLearner,
    ExampleLearningV2Dataset,
    ExampleLearningV2DatasetConfig,
    build_example_learner,
)
from src.stroke_rendering_v2.model import StrokeRenderer, build_stroke_renderer
# Importing from src.strokes_v2 runs its __init__, which does
# `from . import image_embedders` — registering LatentPatchEmbedder (and others)
# — and `from .strokes import Circle` — registering all stroke types.
from src.strokes_v2 import (
    ImageEmbedder,
    StrokeDataset,
    StrokeEmbedder,
    build_stroke_embedder,
    get_image_embedder_class,
    vae_decode,
)

from .config import ExampleLearningV2Config


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def setup_datasets(
    cfg: ExampleLearningV2Config,
    logger: logging.Logger,
    device: torch.device,
) -> tuple[ExampleLearningV2Dataset, DataLoader, DataLoader]:
    """Load stroke datasets and build separate train/test DataLoaders.

    The underlying stroke pool for each dataset is partitioned by
    cfg.training.stroke_train_fraction: the first fraction is used for
    training, the remainder exclusively for test evaluation.  This prevents
    the renderer from memorising test strokes seen during training.
    """
    stroke_datasets = [
        StrokeDataset.load_from_dir(Path(d), logger=logger, device=device, mode="latents")
        for d in cfg.stroke_dataset_dirs
    ]

    frac = cfg.training.stroke_train_fraction
    train_ranges = [(0, int(len(ds) * frac)) for ds in stroke_datasets]
    test_ranges  = [(int(len(ds) * frac), len(ds)) for ds in stroke_datasets]

    for i, ds in enumerate(stroke_datasets):
        n_train = train_ranges[i][1]
        n_test  = len(ds) - n_train
        logger.info(
            f"  stroke_datasets[{i}] ({ds.config.stroke_name}): "
            f"{n_train} train strokes / {n_test} test strokes "
            f"(of {len(ds)} total, fraction={frac})"
        )

    common = dict(
        stroke_datasets=stroke_datasets,
        num_examples=cfg.num_examples,
        num_query=cfg.num_query,
        max_num_params=cfg.max_num_params,
        augments=cfg.augments,
    )
    train_dataset = ExampleLearningV2Dataset(
        ExampleLearningV2DatasetConfig(
            **common,
            length=cfg.training.train_size,
            seed=cfg.dataset_seed,
            stroke_ranges=train_ranges,
        ),
        logger=logger,
    )
    test_dataset = ExampleLearningV2Dataset(
        ExampleLearningV2DatasetConfig(
            **common,
            length=cfg.training.test_size,
            seed=cfg.dataset_seed + 1,   # distinct seed so test items differ from train
            stroke_ranges=test_ranges,
        ),
        logger=logger,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.training.batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=cfg.training.batch_size,
    )
    return train_dataset, train_loader, test_loader


def setup_unseen_loader(
    cfg: ExampleLearningV2Config,
    logger: logging.Logger,
    device: torch.device,
) -> DataLoader | None:
    """Build an evaluation DataLoader for unseen strokes, or return None.

    Uses cfg.training.test_size samples with the same num_examples, num_query,
    max_num_params, and dataset_seed as the primary dataset.
    """
    if not cfg.unseen_stroke_dataset_dirs:
        return None

    unseen_stroke_datasets = [
        StrokeDataset.load_from_dir(Path(d), logger=logger, device=device, mode="latents")
        for d in cfg.unseen_stroke_dataset_dirs
    ]
    dataset_cfg = ExampleLearningV2DatasetConfig(
        stroke_datasets=unseen_stroke_datasets,
        num_examples=cfg.num_examples,
        num_query=cfg.num_query,
        max_num_params=cfg.max_num_params,
        length=cfg.training.test_size,
        seed=cfg.dataset_seed,
        augments=cfg.augments,
    )
    unseen_dataset = ExampleLearningV2Dataset(dataset_cfg, logger=logger)
    return DataLoader(unseen_dataset, batch_size=cfg.training.batch_size)


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

LATENT_CHANNELS = 4  # VAE latent always has 4 channels


def load_pretrained_stroke_models(
    cfg: ExampleLearningV2Config,
    device: torch.device,
    logger: logging.Logger,
) -> tuple[StrokeEmbedder, StrokeRenderer]:
    """Load stroke embedder and renderer from a pretrained stroke_rendering_v2 run."""
    from src.stroke_rendering_v2.run import StrokeRenderingV2Run

    run_dir = Path(cfg.pretrained_stroke_rendering_run_dir)
    logger.info(
        f"Loading pretrained stroke models from {run_dir} "
        f"(checkpoint: '{cfg.pretrained_checkpoint}')..."
    )
    embedder, renderer = StrokeRenderingV2Run.load_models(
        run_dir, cfg.pretrained_checkpoint, device
    )
    logger.info(
        f"Loaded StrokeEmbedder ({type(embedder).__name__}): "
        f"{sum(p.numel() for p in embedder.parameters()):,} params | "
        f"StrokeRenderer ({type(renderer).__name__}): "
        f"{sum(p.numel() for p in renderer.parameters()):,} params"
    )
    return embedder, renderer


def setup_new_models(
    cfg: ExampleLearningV2Config,
    pretrained_renderer: StrokeRenderer,
    logger: logging.Logger,
    device: torch.device,
    stroke_embedder: StrokeEmbedder,
    stroke_datasets: list[StrokeDataset],
) -> tuple[ImageEmbedder, ExampleLearner, StrokeRenderer]:
    """Build image embedder and example learner; adapt renderer to conditioned form."""
    cond_dim = cfg.example_learner["cond_dim"]

    # Image embedder — inject dataset-derived spatial dimensions
    ref_ds = stroke_datasets[0]
    image_embedder_cfg = {
        **cfg.image_embedder,
        "image_size":     ref_ds.config.image_size // 8,
        "image_channels": LATENT_CHANNELS,
    }
    embedder_cls, embedder_config_cls = get_image_embedder_class(cfg.image_embedder["type"])
    image_embedder = embedder_cls(embedder_config_cls(**image_embedder_cfg)).to(device)

    # Validate embedding dimension consistency: stroke embedder, image embedder, and
    # example learner hidden_size must all agree so tokens can be concatenated directly.
    stroke_dim = stroke_embedder.embedding_dim()
    image_dim  = image_embedder.config.embedding_dim
    hidden_dim = cfg.example_learner["hidden_size"]
    if not (stroke_dim == image_dim == hidden_dim):
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"stroke_embedder.embedding_dim()={stroke_dim}, "
            f"image_embedder.embedding_dim={image_dim}, "
            f"example_learner.hidden_size={hidden_dim}. "
            f"All three must be equal."
        )

    # For multi-token stroke embedders, the dataset pads params to max_num_params
    # before they reach the embedder. Validate that max_num_params matches the
    # embedder's expected sequence length so there's no silent shape mismatch.
    if stroke_embedder.num_tokens() > 1 and cfg.max_num_params != stroke_embedder.num_tokens():
        raise ValueError(
            f"max_num_params={cfg.max_num_params} must equal "
            f"stroke_embedder.num_tokens()={stroke_embedder.num_tokens()} "
            f"for multi-token embedder '{type(stroke_embedder).__name__}'. "
            f"The dataset pads stroke params to max_num_params, which must match "
            f"the embedder's expected sequence length."
        )

    # Example learner
    example_learner = build_example_learner({**cfg.example_learner,
                                             "num_examples": cfg.num_examples}).to(device)

    # Conditioned renderer via weight surgery on pretrained weights
    renderer = type(pretrained_renderer).from_unconditioned(
        config=pretrained_renderer.config,
        cond_dim=cond_dim,
        state_dict=pretrained_renderer.state_dict(),
    ).to(device)

    img_params   = sum(p.numel() for p in image_embedder.parameters())
    el_params    = sum(p.numel() for p in example_learner.parameters())
    rend_params  = sum(p.numel() for p in renderer.parameters())
    logger.info(
        f"ImageEmbedder ({type(image_embedder).__name__}): {img_params:,} params | "
        f"ExampleLearner ({type(example_learner).__name__}): {el_params:,} params | "
        f"Conditioned renderer ({type(renderer).__name__}): {rend_params:,} params"
    )
    return image_embedder, example_learner, renderer


def setup_stroke_models_from_scratch(
    cfg: ExampleLearningV2Config,
    stroke_datasets: list[StrokeDataset],
    logger: logging.Logger,
    device: torch.device,
) -> tuple[StrokeEmbedder, ImageEmbedder, ExampleLearner, StrokeRenderer]:
    """Build all four models from config, with no pretrained weights.

    Unlike the pretrained path there is no weight surgery: the renderer is
    instantiated directly with ``cond_dim`` set so its AdaLN pathway is
    live from the very first gradient step.

    Injected fields (not required in the user-facing config dicts):
      stroke_embedder : num_stroke_params  — from first stroke dataset's num_params
      stroke_renderer : embedding_dim, image_size, image_channels,
                        num_stroke_tokens, cond_dim
    """
    # Use the first stroke dataset to resolve dataset-level hyperparameters.
    # All stroke datasets share the same image_size within an experiment.
    ref_ds = stroke_datasets[0]
    num_stroke_params = ref_ds.num_params
    renderer_image_size = ref_ds.config.image_size // 8   # VAE latent spatial size

    cond_dim = cfg.example_learner["cond_dim"]

    assert cfg.stroke_embedder is not None and cfg.stroke_renderer is not None

    # ── Stroke embedder ──
    stroke_emb = build_stroke_embedder(
        {**cfg.stroke_embedder, "num_stroke_params": num_stroke_params}
    ).to(device)

    # ── Image embedder ──
    embedder_cls, embedder_config_cls = get_image_embedder_class(cfg.image_embedder["type"])
    image_emb = embedder_cls(embedder_config_cls(**cfg.image_embedder)).to(device)

    stroke_dim = stroke_emb.embedding_dim()
    image_dim  = image_emb.config.embedding_dim
    hidden_dim = cfg.example_learner["hidden_size"]
    if not (stroke_dim == image_dim == hidden_dim):
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"stroke_embedder.embedding_dim()={stroke_dim}, "
            f"image_embedder.embedding_dim={image_dim}, "
            f"example_learner.hidden_size={hidden_dim}. "
            f"All three must be equal."
        )
    if stroke_emb.num_tokens() > 1 and cfg.max_num_params != stroke_emb.num_tokens():
        raise ValueError(
            f"max_num_params={cfg.max_num_params} must equal "
            f"stroke_embedder.num_tokens()={stroke_emb.num_tokens()} "
            f"for multi-token embedder '{type(stroke_emb).__name__}'."
        )

    # ── Example learner ──
    learner = build_example_learner(
        {**cfg.example_learner, "num_examples": cfg.num_examples}
    ).to(device)

    # ── Renderer (conditioned from the start via cond_dim) ──
    renderer = build_stroke_renderer(
        {
            **cfg.stroke_renderer,
            "embedding_dim": stroke_emb.embedding_dim(),
            "image_size": renderer_image_size,
            "image_channels": LATENT_CHANNELS,
            "num_stroke_tokens": stroke_emb.num_tokens(),
            "cond_dim": cond_dim,
        }
    ).to(device)

    se_p   = sum(p.numel() for p in stroke_emb.parameters())
    ie_p   = sum(p.numel() for p in image_emb.parameters())
    el_p   = sum(p.numel() for p in learner.parameters())
    rend_p = sum(p.numel() for p in renderer.parameters())
    logger.info(
        f"[from-scratch] StrokeEmbedder ({type(stroke_emb).__name__}): {se_p:,} | "
        f"ImageEmbedder ({type(image_emb).__name__}): {ie_p:,} | "
        f"ExampleLearner ({type(learner).__name__}): {el_p:,} | "
        f"Renderer ({type(renderer).__name__}, cond_dim={cond_dim}): {rend_p:,}"
    )
    return stroke_emb, image_emb, learner, renderer


# ---------------------------------------------------------------------------
# Optimizer and scheduler
# ---------------------------------------------------------------------------

def make_optimizer_scheduler(
    cfg: ExampleLearningV2Config,
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
) -> tuple[torch.optim.Optimizer, Any]:
    t = cfg.training
    optimizer = torch.optim.AdamW(
        [
            {"params": stroke_embedder.parameters(), "lr": t.lr_stroke_embedder},
            {"params": image_embedder.parameters(), "lr": t.lr_image_embedder},
            {"params": example_learner.parameters(), "lr": t.lr_example_learner},
            {"params": renderer.parameters(),        "lr": t.lr_renderer},
        ],
        weight_decay=t.weight_decay,
    )

    schedulers: list = []
    milestones: list[int] = []
    remaining = t.epochs

    if t.warmup_epochs > 0:
        schedulers.append(
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-8, end_factor=1.0,
                total_iters=t.warmup_epochs,
            )
        )
        milestones.append(t.warmup_epochs)
        remaining -= t.warmup_epochs

    if t.scheduler == "cosine":
        schedulers.append(
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, remaining)
            )
        )

    if len(schedulers) == 0:
        return optimizer, None
    if len(schedulers) == 1:
        return optimizer, schedulers[0]
    return optimizer, torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=schedulers, milestones=milestones
    )


# ---------------------------------------------------------------------------
# Forward pass helpers (shared by train and eval)
# ---------------------------------------------------------------------------

def _forward(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
    example_latents: torch.Tensor,   # (B, E, C, H, W)
    example_params: torch.Tensor,    # (B, E, max_num_params, 4)
    query_params: torch.Tensor,      # (B, Q, max_num_params, 4)
    zero_cond: bool = False,
) -> torch.Tensor:                   # (B*Q, C, H, W)
    B, E = example_latents.shape[:2]
    Q = query_params.shape[1]

    # Embed query stroke params: (B*Q, P, 4) → (B*Q, T, D)
    q_tokens = stroke_embedder(query_params.flatten(0, 1))

    if zero_cond:
        # Pass cond=None so the renderer uses its internal zero-conditioning path,
        # bypassing cond_proj entirely. This matches cond=None inference exactly.
        return renderer(q_tokens, cond=None)

    # Embed example images: (B*E, C, H, W) → (B*E, I, D) → (B, E, I, D)
    img_tokens = image_embedder(example_latents.flatten(0, 1)).unflatten(0, (B, E))

    # Embed example stroke params: (B*E, P, 4) → (B*E, T, D) → (B, E, T, D)
    ex_tokens = stroke_embedder(example_params.flatten(0, 1)).unflatten(0, (B, E))

    # Aggregate into conditioning vector: (B, cond_dim)
    cond = example_learner(img_tokens, ex_tokens)

    # Expand cond to match flattened queries: (B*Q, cond_dim)
    cond_expanded = cond.unsqueeze(1).expand(-1, Q, -1).flatten(0, 1)

    # Render: (B*Q, T, D) × (B*Q, cond_dim) → (B*Q, C, H, W)
    return renderer(q_tokens, cond=cond_expanded)


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

def train_epoch(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> float:
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.train()

    total_loss = 0.0
    for batch in dataloader:
        _, example_latents, example_params, query_latents, query_params = batch
        example_latents = example_latents.to(device)
        example_params  = example_params.to(device)
        query_latents   = query_latents.to(device)
        query_params    = query_params.to(device)

        optimizer.zero_grad()

        preds   = _forward(stroke_embedder, image_embedder, example_learner, renderer,
                           example_latents, example_params, query_params)
        targets = query_latents.flatten(0, 1)
        loss    = F.mse_loss(preds, targets)
        loss.backward()

        if grad_clip > 0:
            all_params = (
                list(stroke_embedder.parameters()) +
                list(image_embedder.parameters()) +
                list(example_learner.parameters()) +
                list(renderer.parameters())
            )
            torch.nn.utils.clip_grad_norm_(all_params, grad_clip)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    vae: Any = None,
    vis_batch_size: int | None = None,
    zero_cond: bool = False,
) -> tuple[float, "wandb.Image | None", "wandb.Image | None"]:
    """Evaluate all batches; optionally produce two wandb visualisation grids.

    When vis_batch_size and vae are provided, returns two grids built from the
    last test batch (n = min(vis_batch_size, batch_size) rows each):

    examples_grid  — n rows × num_examples columns of decoded example images.
    queries_grid   — n rows × 2*num_query columns, alternating
                     [gt_q0 | pred_q0 | gt_q1 | pred_q1 | …].

    When zero_cond=True, the conditioning vector from the example learner is
    replaced with zeros before passing to the renderer, measuring how much the
    renderer relies on the conditioning signal.
    """
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.eval()

    total_loss = 0.0
    last_batch: tuple | None = None

    for batch in dataloader:
        _, example_latents, example_params, query_latents, query_params = batch
        example_latents = example_latents.to(device)
        example_params  = example_params.to(device)
        query_latents   = query_latents.to(device)
        query_params    = query_params.to(device)

        preds   = _forward(stroke_embedder, image_embedder, example_learner, renderer,
                           example_latents, example_params, query_params,
                           zero_cond=zero_cond)
        targets = query_latents.flatten(0, 1)
        total_loss += F.mse_loss(preds, targets).item()
        last_batch = (example_latents, query_latents, preds)

    avg_loss = total_loss / len(dataloader)

    if vis_batch_size is None or vae is None or last_batch is None:
        return avg_loss, None, None

    example_latents, query_latents, preds = last_batch
    n = min(vis_batch_size, example_latents.shape[0])
    B, E = example_latents.shape[:2]
    Q    = query_latents.shape[1]

    def _decode(latents: torch.Tensor) -> torch.Tensor:
        """Decode a batch of latents to RGB, returning a CPU tensor in [0, 1]."""
        return vae_decode(vae, latents).cpu().clamp(0, 1)

    # ---- Grid 1: examples — n rows × E columns ---------------------------
    # Flatten (n, E, C, H, W) → (n*E, C, H, W), decode, make_grid with nrow=E.
    ex_rgb = _decode(example_latents[:n].flatten(0, 1))     # (n*E, 3, H, W)
    examples_grid_t = vutils.make_grid(ex_rgb, nrow=E, padding=2)
    examples_img = wandb.Image(
        (examples_grid_t.permute(1, 2, 0).numpy() * 255).astype("uint8"),
        caption="columns = example_0 … example_{E-1}",
    )

    # ---- Grid 2: queries — n rows × 2*Q columns --------------------------
    # Decode all ground-truth and predicted query latents.
    gt_rgb   = _decode(query_latents[:n].flatten(0, 1))          # (n*Q, 3, H, W)
    pred_rgb = _decode(preds.unflatten(0, (B, Q))[:n].flatten(0, 1))  # (n*Q, 3, H, W)

    # Reshape to (n, Q, 3, H, W) then interleave gt/pred along the Q axis.
    C3, H, W = gt_rgb.shape[1:]
    gt_nq   = gt_rgb.reshape(n, Q, C3, H, W)
    pred_nq = pred_rgb.reshape(n, Q, C3, H, W)
    # stack at dim 2 → (n, Q, 2, C3, H, W) → reshape → (n, 2*Q, C3, H, W)
    # column order: gt_q0, pred_q0, gt_q1, pred_q1, …
    interleaved = torch.stack([gt_nq, pred_nq], dim=2).reshape(n, 2 * Q, C3, H, W)
    queries_grid_t = vutils.make_grid(interleaved.flatten(0, 1), nrow=2 * Q, padding=2)
    queries_img = wandb.Image(
        (queries_grid_t.permute(1, 2, 0).numpy() * 255).astype("uint8"),
        caption="alternating columns: gt_q0 | pred_q0 | gt_q1 | pred_q1 | …",
    )

    return avg_loss, examples_img, queries_img


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def save_checkpoint(
    run_dir: Path,
    stroke_embedder: StrokeEmbedder,
    image_embedder: ImageEmbedder,
    example_learner: ExampleLearner,
    renderer: StrokeRenderer,
    config: dict,
    epoch: int,
    test_loss: float,
    name: str = "final",
) -> None:
    """Save all four model state dicts alongside their configs."""
    run_meta = {"config": config, "epoch": epoch, "test_loss": test_loss}
    for model_key, model in [
        ("stroke_embedder", stroke_embedder),
        ("image_embedder",  image_embedder),
        ("example_learner", example_learner),
        ("renderer",        renderer),
    ]:
        torch.save(
            {
                "state_dict":   model.state_dict(),
                "model_config": model.config.model_dump(),
                **run_meta,
            },
            run_dir / f"{name}_{model_key}.pt",
        )


def load_checkpoint(
    run_dir: Path,
    checkpoint_name: str = "final",
    device: torch.device = torch.device("cpu"),
) -> tuple[StrokeEmbedder, ImageEmbedder, ExampleLearner, StrokeRenderer]:
    """Reconstruct all four models from a saved checkpoint."""
    from src.strokes_v2.stroke_embedder import build_stroke_embedder

    def _load(key: str) -> dict:
        return torch.load(
            run_dir / f"{checkpoint_name}_{key}.pt",
            map_location=device,
            weights_only=False,
        )

    se_ckpt  = _load("stroke_embedder")
    ie_ckpt  = _load("image_embedder")
    el_ckpt  = _load("example_learner")
    rnd_ckpt = _load("renderer")

    stroke_embedder = build_stroke_embedder(se_ckpt["model_config"])
    stroke_embedder.load_state_dict(se_ckpt["state_dict"])
    stroke_embedder = stroke_embedder.to(device).eval()

    ie_cfg = ie_ckpt["model_config"]
    ie_cls, ie_config_cls = get_image_embedder_class(ie_cfg["type"])
    image_embedder = ie_cls(ie_config_cls(**ie_cfg))
    image_embedder.load_state_dict(ie_ckpt["state_dict"])
    image_embedder = image_embedder.to(device).eval()

    example_learner = build_example_learner(el_ckpt["model_config"])
    example_learner.load_state_dict(el_ckpt["state_dict"])
    example_learner = example_learner.to(device).eval()

    renderer = build_stroke_renderer(rnd_ckpt["model_config"])
    renderer.load_state_dict(rnd_ckpt["state_dict"])
    renderer = renderer.to(device).eval()

    return stroke_embedder, image_embedder, example_learner, renderer
