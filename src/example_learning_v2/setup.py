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

LATENT_CHANNELS = 4  # VAE latent always has 4 channels


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def setup_datasets(
    cfg: ExampleLearningV2Config,
    logger: logging.Logger,
    device: torch.device,
    batch_size: int | None = None,
    seed_hash: int | None = None,
) -> tuple[ExampleLearningV2Dataset, DataLoader, DataLoader]:
    """Load stroke datasets and build separate train/test DataLoaders.

    The underlying stroke pool for each dataset is partitioned by
    cfg.training.stroke_train_fraction: the first fraction is used for
    training, the remainder exclusively for test evaluation.  This prevents
    the renderer from memorising test strokes seen during training.

    batch_size defaults to cfg.training.batch_size and should be set to the
    per-process batch size in multi-GPU runs.  seed_hash should be set to
    accelerator.process_index so each process generates distinct samples.
    """
    stroke_datasets = [
        StrokeDataset.load_from_dir(Path(d), logger=logger, mode="latents")
        for d in cfg.stroke_dataset_dirs
    ]

    frac = cfg.training.stroke_train_fraction
    # for ds in stroke_datasets:
    #     print(ds.config.name, len(ds))
    train_ranges = [(0, int(len(ds)* ds.examples_per_variant * frac)) for ds in stroke_datasets]
    test_ranges  = [(int(len(ds)* ds.examples_per_variant * frac), len(ds) * ds.examples_per_variant) for ds in stroke_datasets]

    for i, ds in enumerate(stroke_datasets):
        n_train = train_ranges[i][1]
        n_test  = len(ds) - n_train
        logger.info(
            f"  stroke_datasets[{i}] ({ds.config.name}): "
            f"{n_train} train strokes / {n_test} test strokes "
            f"(of {len(ds)} total, fraction={frac})"
        )

    weights = cfg.stroke_weights if cfg.stroke_weights else None
    common = dict(
        stroke_datasets=stroke_datasets,
        num_examples=cfg.num_examples,
        num_query=cfg.num_query,
        max_num_params=cfg.max_num_params,
        augments=cfg.augments,
        stroke_weights=weights,
    )
    train_dataset = ExampleLearningV2Dataset(
        ExampleLearningV2DatasetConfig(
            **common,
            length=cfg.training.train_size,
            seed=cfg.dataset_seed,
            stroke_ranges=train_ranges,
        ),
        logger=logger,
        seed_hash=seed_hash,
    )
    test_dataset = ExampleLearningV2Dataset(
        ExampleLearningV2DatasetConfig(
            **common,
            length=cfg.training.test_size,
            seed=cfg.dataset_seed + 1,   # distinct seed so test items differ from train
            stroke_ranges=test_ranges,
        ),
        logger=logger,
        seed_hash=seed_hash,
    )

    bs = batch_size if batch_size is not None else cfg.training.batch_size
    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=bs)
    return train_dataset, train_loader, test_loader


def setup_unseen_loader(
    cfg: ExampleLearningV2Config,
    logger: logging.Logger,
    device: torch.device,
    batch_size: int | None = None,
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
    unseen_weights = cfg.unseen_stroke_weights if cfg.unseen_stroke_weights else None
    dataset_cfg = ExampleLearningV2DatasetConfig(
        stroke_datasets=unseen_stroke_datasets,
        num_examples=cfg.num_examples,
        num_query=cfg.num_query,
        max_num_params=cfg.max_num_params,
        length=cfg.training.test_size,
        seed=cfg.dataset_seed,
        augments=cfg.augments,
        stroke_weights=unseen_weights,
    )
    unseen_dataset = ExampleLearningV2Dataset(dataset_cfg, logger=logger)
    bs = batch_size if batch_size is not None else cfg.training.batch_size
    return DataLoader(unseen_dataset, batch_size=bs)


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def _check(errors: list[str], condition: bool, msg: str) -> None:
    if not condition:
        errors.append(msg)


def _setup_stroke_embedder(
    cfg: ExampleLearningV2Config,
    ref_ds: StrokeDataset,
    device: torch.device,
) -> StrokeEmbedder:
    if cfg.stroke_embedder_checkpoint is not None:
        embedder = StrokeEmbedder.load(Path(cfg.stroke_embedder_checkpoint), device=device)
        errors: list[str] = []
        _check(errors, embedder.embedding_dim() == cfg.embedding_dim,
               f"  embedding_dim={embedder.embedding_dim()} != cfg.embedding_dim={cfg.embedding_dim}")
        _check(errors, embedder.num_tokens() == cfg.max_num_params,
               f"  num_tokens={embedder.num_tokens()} != cfg.max_num_params={cfg.max_num_params}")
        if errors:
            raise ValueError("stroke_embedder_checkpoint mismatch:\n" + "\n".join(errors))
        return embedder
    return build_stroke_embedder(
        {**cfg.stroke_embedder, "num_stroke_params": ref_ds.num_params}
    ).to(device)


def _setup_image_embedder(
    cfg: ExampleLearningV2Config,
    ref_ds: StrokeDataset,
    device: torch.device,
) -> ImageEmbedder:
    if cfg.image_embedder_checkpoint is not None:
        embedder = ImageEmbedder.load(Path(cfg.image_embedder_checkpoint), device=device)
        expected_size = ref_ds.config.image_size // 8
        errors: list[str] = []
        _check(errors, embedder.config.embedding_dim == cfg.embedding_dim,
               f"  embedding_dim={embedder.config.embedding_dim} != cfg.embedding_dim={cfg.embedding_dim}")
        _check(errors, embedder.config.image_size == expected_size,
               f"  image_size={embedder.config.image_size} != dataset latent size={expected_size}")
        _check(errors, embedder.config.image_channels == LATENT_CHANNELS,
               f"  image_channels={embedder.config.image_channels} != LATENT_CHANNELS={LATENT_CHANNELS}")
        if errors:
            raise ValueError("image_embedder_checkpoint mismatch:\n" + "\n".join(errors))
        return embedder
    embedder_cls, embedder_config_cls = get_image_embedder_class(cfg.image_embedder["type"])
    return embedder_cls(embedder_config_cls(**{
        **cfg.image_embedder,
        "image_size":     ref_ds.config.image_size // 8,
        "image_channels": LATENT_CHANNELS,
    })).to(device)


def _setup_example_learner(
    cfg: ExampleLearningV2Config,
    device: torch.device,
) -> ExampleLearner:
    if cfg.example_learner_checkpoint is not None:
        learner = ExampleLearner.load(Path(cfg.example_learner_checkpoint), device=device)
        errors: list[str] = []
        _check(errors, learner.config.hidden_size == cfg.embedding_dim,
               f"  hidden_size={learner.config.hidden_size} != cfg.embedding_dim={cfg.embedding_dim}")
        _check(errors, learner.config.cond_dim == cfg.embedding_dim,
               f"  cond_dim={learner.config.cond_dim} != cfg.embedding_dim={cfg.embedding_dim}")
        _check(errors, learner.config.num_examples == cfg.num_examples,
               f"  num_examples={learner.config.num_examples} != cfg.num_examples={cfg.num_examples}")
        if errors:
            raise ValueError("example_learner_checkpoint mismatch:\n" + "\n".join(errors))
        return learner
    return build_example_learner(cfg.example_learner).to(device)


def _setup_stroke_renderer(
    cfg: ExampleLearningV2Config,
    stroke_emb: StrokeEmbedder,
    learner: ExampleLearner,
    ref_ds: StrokeDataset,
    device: torch.device,
) -> StrokeRenderer:
    cond_dim = learner.config.cond_dim
    if cfg.stroke_renderer_checkpoint is not None:
        renderer = StrokeRenderer.load(Path(cfg.stroke_renderer_checkpoint), device=device)
        if renderer.config.cond_dim is None:
            # Unconditioned checkpoint (stroke_rendering_v2): apply weight surgery.
            renderer = type(renderer).from_unconditioned(
                config=renderer.config,
                cond_dim=cond_dim,
                state_dict=renderer.state_dict(),
            )
        expected_size = ref_ds.config.image_size // 8
        errors: list[str] = []
        _check(errors, renderer.config.embedding_dim == stroke_emb.embedding_dim(),
               f"  embedding_dim={renderer.config.embedding_dim} != stroke_embedder.embedding_dim()={stroke_emb.embedding_dim()}")
        _check(errors, renderer.config.image_size == expected_size,
               f"  image_size={renderer.config.image_size} != dataset latent size={expected_size}")
        _check(errors, renderer.config.image_channels == LATENT_CHANNELS,
               f"  image_channels={renderer.config.image_channels} != LATENT_CHANNELS={LATENT_CHANNELS}")
        _check(errors, renderer.config.cond_dim == cond_dim,
               f"  cond_dim={renderer.config.cond_dim} != example_learner.cond_dim={cond_dim}")
        if errors:
            raise ValueError("stroke_renderer_checkpoint mismatch:\n" + "\n".join(errors))
        return renderer.to(device)
    return build_stroke_renderer({
        **cfg.stroke_renderer,
        "embedding_dim":    stroke_emb.embedding_dim(),
        "image_size":       ref_ds.config.image_size // 8,
        "image_channels":   LATENT_CHANNELS,
        "num_stroke_tokens": stroke_emb.num_tokens(),
        "cond_dim":         cond_dim,
    }).to(device)


def setup_models(
    cfg: ExampleLearningV2Config,
    stroke_datasets: list[StrokeDataset],
    logger: logging.Logger,
    device: torch.device,
) -> tuple[StrokeEmbedder, ImageEmbedder, ExampleLearner, StrokeRenderer]:
    """Set up all four models, loading from checkpoints or building from config.

    Each model independently uses its ``*_checkpoint`` field when set;
    otherwise the corresponding config dict is used to build from scratch.
    """
    ref_ds = stroke_datasets[0]

    stroke_emb  = _setup_stroke_embedder(cfg, ref_ds, device)
    image_emb   = _setup_image_embedder(cfg, ref_ds, device)
    learner     = _setup_example_learner(cfg, device)
    renderer    = _setup_stroke_renderer(cfg, stroke_emb, learner, ref_ds, device)

    # Cross-model consistency checks
    stroke_dim = stroke_emb.embedding_dim()
    image_dim  = image_emb.config.embedding_dim
    hidden_dim = learner.config.hidden_size
    if not (stroke_dim == image_dim == hidden_dim):
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"stroke_embedder={stroke_dim}, image_embedder={image_dim}, "
            f"example_learner.hidden_size={hidden_dim}. All three must be equal."
        )
    if stroke_emb.num_tokens() > 1 and cfg.max_num_params != stroke_emb.num_tokens():
        raise ValueError(
            f"max_num_params={cfg.max_num_params} must equal "
            f"stroke_embedder.num_tokens()={stroke_emb.num_tokens()}."
        )

    def _p(m: torch.nn.Module) -> str:
        return f"{sum(p.numel() for p in m.parameters()):,}"
    logger.info(
        f"StrokeEmbedder ({type(stroke_emb).__name__}): {_p(stroke_emb)} | "
        f"ImageEmbedder ({type(image_emb).__name__}): {_p(image_emb)} | "
        f"ExampleLearner ({type(learner).__name__}): {_p(learner)} | "
        f"Renderer ({type(renderer).__name__}): {_p(renderer)}"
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
    return_cond: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Single forward pass: embed examples → cond → render queries.

    Returns:
        preds: (B*Q, C, H, W)
        cond:  (B, cond_dim) — only if return_cond=True.  None when zero_cond=True
               (the learner is skipped and no cond vector is produced).
    """
    B, E = example_latents.shape[:2]
    Q = query_params.shape[1]

    # Embed query stroke params: (B*Q, P, 4) → (B*Q, T, D)
    q_tokens = stroke_embedder(query_params.flatten(0, 1))

    if zero_cond:
        # Pass cond=None so the renderer uses its internal zero-conditioning path,
        # bypassing cond_proj entirely. This matches cond=None inference exactly.
        preds = renderer(q_tokens, cond=None)
        return (preds, None) if return_cond else preds

    # Embed example images: (B*E, C, H, W) → (B*E, I, D) → (B, E, I, D)
    img_tokens = image_embedder(example_latents.flatten(0, 1)).unflatten(0, (B, E))

    # Embed example stroke params: (B*E, P, 4) → (B*E, T, D) → (B, E, T, D)
    ex_tokens = stroke_embedder(example_params.flatten(0, 1)).unflatten(0, (B, E))

    # Aggregate into conditioning vector: (B, cond_dim)
    cond = example_learner(img_tokens, ex_tokens)

    # Expand cond to match flattened queries: (B*Q, cond_dim)
    cond_expanded = cond.unsqueeze(1).expand(-1, Q, -1).flatten(0, 1)

    # Render: (B*Q, T, D) × (B*Q, cond_dim) → (B*Q, C, H, W)
    preds = renderer(q_tokens, cond=cond_expanded)
    return (preds, cond) if return_cond else preds


# ---------------------------------------------------------------------------
# Auxiliary single-view SupCon loss on the learner's cond vector
# ---------------------------------------------------------------------------

def _supcon_single_view(
    z: torch.Tensor,            # (B, D) — one cond vector per batch item
    stroke_idx: torch.Tensor,   # (B,)   — integer stroke type labels
    temperature: float,
) -> tuple[torch.Tensor, float, float]:
    """Single-view Supervised Contrastive loss (Khosla et al., 2020).

    Every item serves simultaneously as anchor and as positive/negative for every
    other item.  Items sharing ``stroke_idx`` are positives; items with different
    ``stroke_idx`` are negatives.  No second view is sampled — this relies on the
    batch containing multiple items per stroke class, which is guaranteed by the
    v2 dataset's per-item stroke sampling.

    Rows with no positives (e.g. a singleton class in the batch) are dropped
    from the loss average so they contribute nothing and don't introduce bias.

    Returns:
        loss:     scalar tensor (differentiable; zero-valued tensor if no row has
                  a positive, so gradient is defined).
        pos_sim:  mean cosine similarity of positive pairs (diagnostic, detached).
        neg_sim:  mean cosine similarity of negative pairs (diagnostic, detached).
    """
    B = z.shape[0]
    z = F.normalize(z, dim=1)               # (B, D)
    sim_raw = z @ z.T                       # (B, B)

    self_mask = torch.eye(B, dtype=torch.bool, device=z.device)
    pos_mask = (stroke_idx.unsqueeze(0) == stroke_idx.unsqueeze(1)) & ~self_mask

    with torch.no_grad():
        neg_mask = ~self_mask & ~pos_mask
        pos_sim = sim_raw[pos_mask].mean().item() if pos_mask.any() else 0.0
        neg_sim = sim_raw[neg_mask].mean().item() if neg_mask.any() else 0.0

    sim = sim_raw / temperature
    log_denom = torch.logsumexp(sim.masked_fill(self_mask, float("-inf")), dim=1)
    log_prob  = sim - log_denom.unsqueeze(1)

    n_pos = pos_mask.sum(dim=1).clamp(min=1)
    loss_per_row = -(log_prob * pos_mask).sum(dim=1) / n_pos
    has_pos = pos_mask.any(dim=1)
    loss = loss_per_row[has_pos].mean() if has_pos.any() else z.sum() * 0.0

    return loss, pos_sim, neg_sim


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

_METRIC_KEYS = ("loss", "loss_contrastive", "pos_sim", "neg_sim")


def train_epoch(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    temperature: float,
    lambda_contrastive: float,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one training epoch.

    Objective per step (what is actually backpropagated):
        total = MSE(renderer(q, z), q_target)
              + lambda_contrastive * SupCon(z, stroke_idx)

    When lambda_contrastive == 0, the SupCon term is skipped entirely (no
    extra compute) and the objective reduces to the original pure-recon v2
    loss.  SupCon metrics are still reported as zeros for consistency.

    Note: ``loss`` in the returned dict always reports the reconstruction term
    only, so runs with and without the contrastive auxiliary are directly
    comparable on that scalar.  ``loss_contrastive`` is logged separately.

    Returns a dict with per-epoch averages of:
        loss (recon only), loss_contrastive, pos_sim, neg_sim.
    """
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.train()

    totals = {k: 0.0 for k in _METRIC_KEYS}

    for batch in dataloader:
        stroke_idx, example_latents, example_params, query_latents, query_params = batch
        stroke_idx      = stroke_idx.to(device)
        example_latents = example_latents.to(device)
        example_params  = example_params.to(device)
        query_latents   = query_latents.to(device)
        query_params    = query_params.to(device)

        optimizer.zero_grad()

        preds, cond = _forward(
            stroke_embedder, image_embedder, example_learner, renderer,
            example_latents, example_params, query_params,
            return_cond=True,
        )
        targets    = query_latents.flatten(0, 1)
        loss_recon = F.mse_loss(preds, targets)

        if lambda_contrastive > 0.0:
            loss_c, pos_sim, neg_sim = _supcon_single_view(
                cond, stroke_idx, temperature,
            )
            total = loss_recon + lambda_contrastive * loss_c
            loss_c_val = loss_c.item()
        else:
            total = loss_recon
            loss_c_val, pos_sim, neg_sim = 0.0, 0.0, 0.0

        total.backward()

        if grad_clip > 0:
            all_params = (
                list(stroke_embedder.parameters()) +
                list(image_embedder.parameters()) +
                list(example_learner.parameters()) +
                list(renderer.parameters())
            )
            torch.nn.utils.clip_grad_norm_(all_params, grad_clip)

        optimizer.step()

        totals["loss"]             += loss_recon.item()
        totals["loss_contrastive"] += loss_c_val
        totals["pos_sim"]          += pos_sim
        totals["neg_sim"]          += neg_sim

    n = len(dataloader)
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def evaluate(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    temperature: float,
    lambda_contrastive: float,
    vae: Any = None,
    vis_batch_size: int | None = None,
    zero_cond: bool = False,
) -> tuple[dict[str, float], "wandb.Image | None", "wandb.Image | None"]:
    """Evaluate all batches; optionally produce two wandb visualisation grids.

    Mirrors ``train_epoch`` but without any backward / optimizer step. Returns
    a metric dict with the same keys as train_epoch plus optional visualisation
    grids from the last batch.  As in train_epoch, ``loss`` reports the
    reconstruction term only (for direct comparability against pure-recon v2
    runs) — the contrastive term is reported separately.

    When ``zero_cond=True``, the conditioning vector from the example learner is
    replaced with zeros before passing to the renderer (measures how much the
    renderer depends on cond).  SupCon cannot be computed in this mode — cond
    is not produced — so contrastive metrics are returned as zeros and only
    ``loss`` is meaningful.

    When ``vis_batch_size`` and ``vae`` are provided, returns two grids built
    from the last test batch (n = min(vis_batch_size, batch_size) rows each):

    examples_grid  — n rows × num_examples columns of decoded example images.
    queries_grid   — n rows × 2*num_query columns, alternating
                     [gt_q0 | pred_q0 | gt_q1 | pred_q1 | …].
    """
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.eval()

    totals = {k: 0.0 for k in _METRIC_KEYS}
    last_batch: tuple | None = None

    for batch in dataloader:
        stroke_idx, example_latents, example_params, query_latents, query_params = batch
        stroke_idx      = stroke_idx.to(device)
        example_latents = example_latents.to(device)
        example_params  = example_params.to(device)
        query_latents   = query_latents.to(device)
        query_params    = query_params.to(device)

        preds, cond = _forward(
            stroke_embedder, image_embedder, example_learner, renderer,
            example_latents, example_params, query_params,
            zero_cond=zero_cond,
            return_cond=True,
        )
        targets    = query_latents.flatten(0, 1)
        loss_recon = F.mse_loss(preds, targets)

        if lambda_contrastive > 0.0 and cond is not None:
            loss_c, pos_sim, neg_sim = _supcon_single_view(
                cond, stroke_idx, temperature,
            )
            loss_c_val = loss_c.item()
        else:
            loss_c_val, pos_sim, neg_sim = 0.0, 0.0, 0.0

        totals["loss"]             += loss_recon.item()
        totals["loss_contrastive"] += loss_c_val
        totals["pos_sim"]          += pos_sim
        totals["neg_sim"]          += neg_sim

        last_batch = (example_latents, query_latents, preds)

    n = len(dataloader)
    metrics = {k: v / n for k, v in totals.items()}

    if vis_batch_size is None or vae is None or last_batch is None:
        return metrics, None, None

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

    return metrics, examples_img, queries_img


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

