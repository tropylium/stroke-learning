import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch.utils.data import DataLoader

from src.example_learning_v2 import ExampleLearner, build_example_learner
from src.stroke_rendering_v2.model import StrokeRenderer, build_stroke_renderer
from src.strokes_v2 import (
    ImageEmbedder,
    StrokeDataset,
    StrokeEmbedder,
    build_stroke_embedder,
    get_image_embedder_class,
    vae_decode,
)

from .config import ContrastiveConfig
from .dataset import ContrastiveDataset, ContrastiveDatasetConfig

LATENT_CHANNELS = 4  # SD VAE always has 4 channels

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def setup_datasets(
    cfg: ContrastiveConfig,
    logger: logging.Logger,
    device: torch.device,
    batch_size: int | None = None,
    seed_hash: int | None = None,
) -> tuple[ContrastiveDataset, DataLoader, DataLoader]:
    """Load stroke datasets and build separate train/test ContrastiveDataLoaders.

    seed_hash should be set to accelerator.process_index in multi-GPU runs so
    that each process generates distinct data for the same item indices.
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
            f"{n_train} train / {n_test} test (of {len(ds)} total, fraction={frac})"
        )

    weights = cfg.stroke_weights if cfg.stroke_weights else None

    common = dict(
        stroke_datasets=stroke_datasets,
        num_examples=cfg.num_examples,
        max_num_params=cfg.max_num_params,
        augments=cfg.augments,
        stroke_weights=weights,
    )
    train_dataset = ContrastiveDataset(
        ContrastiveDatasetConfig(
            **common,
            length=cfg.training.train_size,
            seed=cfg.dataset_seed,
            stroke_ranges=train_ranges,
        ),
        logger=logger,
        seed_hash=seed_hash,
    )
    test_dataset = ContrastiveDataset(
        ContrastiveDatasetConfig(
            **common,
            length=cfg.training.test_size,
            seed=cfg.dataset_seed + 1,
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
    cfg: ContrastiveConfig,
    logger: logging.Logger,
    device: torch.device,
    batch_size: int | None = None,
) -> tuple["ContrastiveDataset | None", "DataLoader | None"]:
    """Build an evaluation dataset + DataLoader for unseen strokes.

    Returns (None, None) when unseen strokes are not configured or when fewer
    than 2 unseen types are provided (contrastive loss requires >= 2 types).
    """
    if not cfg.unseen_stroke_dataset_dirs:
        return None, None

    unseen_stroke_datasets = [
        StrokeDataset.load_from_dir(Path(d), logger=logger, device=device, mode="latents")
        for d in cfg.unseen_stroke_dataset_dirs
    ]
    if len(unseen_stroke_datasets) < 2:
        logger.warning(
            "unseen_stroke_dataset_dirs has fewer than 2 stroke types — "
            "contrastive loss requires at least 2 types. "
            "Unseen evaluation will be skipped."
        )
        return None, None

    unseen_weights = cfg.unseen_stroke_weights if cfg.unseen_stroke_weights else None
    dataset_cfg = ContrastiveDatasetConfig(
        stroke_datasets=unseen_stroke_datasets,
        num_examples=cfg.num_examples,
        max_num_params=cfg.max_num_params,
        length=cfg.training.test_size,
        seed=cfg.dataset_seed,
        augments=cfg.augments,
        stroke_weights=unseen_weights,
    )
    unseen_dataset = ContrastiveDataset(dataset_cfg, logger=logger)
    bs = batch_size if batch_size is not None else cfg.training.batch_size
    return unseen_dataset, DataLoader(unseen_dataset, batch_size=bs)


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def setup_models(
    cfg: ContrastiveConfig,
    stroke_datasets: list[StrokeDataset],
    logger: logging.Logger,
    device: torch.device,
) -> tuple[StrokeEmbedder, ImageEmbedder, ExampleLearner, StrokeRenderer]:
    """Build all four models from config with randomly initialised weights.

    Injected fields (not required in the user-facing config dicts):
      stroke_embedder : num_stroke_params — from first stroke dataset's num_params
      stroke_renderer : embedding_dim / image_size / image_channels /
                        num_stroke_tokens / cond_dim — all derived below
    """
    ref_ds = stroke_datasets[0]
    num_stroke_params = ref_ds.num_params
    latent_image_size = ref_ds.config.image_size // 8   # VAE latent spatial size

    # ── Stroke embedder ──
    stroke_emb = build_stroke_embedder(
        {**cfg.stroke_embedder, "num_stroke_params": num_stroke_params}
    ).to(device)

    # ── Image embedder (inject dataset-derived spatial dims last so they win
    # over any placeholder values present in the sub-config) ──
    embedder_cls, embedder_config_cls = get_image_embedder_class(cfg.image_embedder["type"])
    image_emb = embedder_cls(embedder_config_cls(**{
        **cfg.image_embedder,
        "image_size":     latent_image_size,
        "image_channels": LATENT_CHANNELS,
    })).to(device)

    # ── Dimension consistency check ──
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

    # ── Stroke renderer (conditioned on example_learner's cond_dim) ──
    renderer = build_stroke_renderer({
        **cfg.stroke_renderer,
        "embedding_dim":     stroke_emb.embedding_dim(),
        "image_size":        latent_image_size,
        "image_channels":    LATENT_CHANNELS,
        "num_stroke_tokens": stroke_emb.num_tokens(),
        "cond_dim":          cfg.embedding_dim,
    }).to(device)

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
    cfg: ContrastiveConfig,
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
) -> tuple[torch.optim.Optimizer, Any]:
    t = cfg.training
    optimizer = torch.optim.AdamW(
        [
            {"params": stroke_embedder.parameters(), "lr": t.lr_stroke_embedder},
            {"params": image_embedder.parameters(),  "lr": t.lr_image_embedder},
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
# Forward pass and NT-Xent loss
# ---------------------------------------------------------------------------

def _embed_view(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    latents: torch.Tensor,   # (B, E, C, H, W)
    params: torch.Tensor,    # (B, E, P, 4)
) -> torch.Tensor:           # (B, cond_dim)
    """Embed one view (a set of examples) into a stroke program vector."""
    B, E = latents.shape[:2]
    img_tokens = image_embedder(latents.flatten(0, 1)).unflatten(0, (B, E))
    ex_tokens  = stroke_embedder(params.flatten(0, 1)).unflatten(0, (B, E))
    return example_learner(img_tokens, ex_tokens)   # (B, cond_dim)


def _reconstruct_cross_view(
    stroke_embedder: nn.Module,
    renderer: nn.Module,
    cond: torch.Tensor,       # (B, cond_dim) — from the OTHER view
    target_params: torch.Tensor,   # (B, E, P, 4) — params of the view being reconstructed
    target_latents: torch.Tensor,  # (B, E, C, H, W) — ground-truth latents to match
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render latents for every example in ``target_params`` using ``cond``.

    Broadcasts ``cond`` across the E query examples so one (B, cond_dim) vector
    conditions E separate renderer calls per batch element. Returns the
    predicted and ground-truth latents both flattened to (B*E, C, H, W) so the
    caller can pass them straight to F.mse_loss.
    """
    B, E = target_latents.shape[:2]
    stroke_tokens = stroke_embedder(target_params.flatten(0, 1))   # (B*E, T, D)
    cond_expanded = cond.unsqueeze(1).expand(-1, E, -1).flatten(0, 1)  # (B*E, D)
    pred = renderer(stroke_tokens, cond=cond_expanded)             # (B*E, C, H, W)
    gt   = target_latents.flatten(0, 1)                            # (B*E, C, H, W)
    return pred, gt


def supcon_loss(
    z_a: torch.Tensor,          # (B, D) — embeddings for view A
    z_b: torch.Tensor,          # (B, D) — embeddings for view B
    stroke_idx: torch.Tensor,   # (B,)   — integer stroke type labels
    temperature: float,
) -> tuple[torch.Tensor, float, float]:
    """Supervised Contrastive Loss (Khosla et al., 2020).

    Concatenates both views into a single (2B, D) sequence and treats all
    embeddings that share the same stroke_idx as positives for each other.
    This eliminates false negatives that arise in NT-Xent when multiple items
    of the same stroke type happen to appear in the same batch.

    Returns:
        loss:     scalar tensor (differentiable)
        pos_sim:  mean cosine similarity of positive pairs (diagnostic, detached)
        neg_sim:  mean cosine similarity of negative pairs (diagnostic, detached)
    """
    B = z_a.shape[0]
    z = F.normalize(torch.cat([z_a, z_b], dim=0), dim=1)   # (2B, D)
    labels = torch.cat([stroke_idx, stroke_idx], dim=0)     # (2B,)

    sim_raw = z @ z.T   # (2B, 2B) raw cosine similarities

    self_mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    pos_mask  = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~self_mask  # (2B, 2B)

    # ── Diagnostics ─────────────────────────────────────────────────────
    with torch.no_grad():
        neg_mask = ~self_mask & ~pos_mask
        pos_sim = sim_raw[pos_mask].mean().item() if pos_mask.any() else 0.0
        neg_sim = sim_raw[neg_mask].mean().item() if neg_mask.any() else 0.0

    # ── Loss ────────────────────────────────────────────────────────────
    sim = sim_raw / temperature
    # log-denominator: log Σ_{a≠i} exp(sim[i,a])
    log_denom = torch.logsumexp(sim.masked_fill(self_mask, float("-inf")), dim=1)  # (2B,)

    # log-prob of each positive: sim[i,p] - log_denom[i]
    log_prob = sim - log_denom.unsqueeze(1)   # (2B, 2B)

    # Mean log-prob over positives per row; rows with no positives contribute 0
    n_pos = pos_mask.sum(dim=1).clamp(min=1)
    loss_per_row = -(log_prob * pos_mask).sum(dim=1) / n_pos
    # Mask out rows that had no positives (so they don't bias the mean)
    has_pos = pos_mask.any(dim=1)
    loss = loss_per_row[has_pos].mean() if has_pos.any() else z.sum() * 0.0

    return loss, pos_sim, neg_sim


def nt_xent_loss(
    z_a: torch.Tensor,   # (B, D) — embeddings for view A
    z_b: torch.Tensor,   # (B, D) — embeddings for view B
    temperature: float,
) -> tuple[torch.Tensor, float, float]:
    """Normalised temperature-scaled cross-entropy loss (SimCLR / NT-Xent).

    For each of the B items the positive pair is the other view of the same
    stroke type (z_a[i] ↔ z_b[i]).  All 2(B-1) remaining embeddings in the
    concatenated batch are treated as negatives.

    Returns:
        loss:     scalar tensor (differentiable)
        pos_sim:  mean cosine similarity of positive pairs (diagnostic, detached)
        neg_sim:  mean cosine similarity of negative pairs (diagnostic, detached)
    """
    B = z_a.shape[0]
    z = F.normalize(torch.cat([z_a, z_b], dim=0), dim=1)   # (2B, D)

    sim_raw = z @ z.T       # (2B, 2B) — raw cosine similarities

    # ── Diagnostics (no temperature, detached from graph) ──────────────
    with torch.no_grad():
        # Positive pairs: (i, i+B) for i in 0..B-1 (and their transposes).
        pos_sim = sim_raw[:B, B:].diagonal().mean().item()

        # Negative pairs: everything except the diagonal and positive entries.
        self_mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        pos_mask  = torch.zeros(2 * B, 2 * B, dtype=torch.bool, device=z.device)
        pos_mask[:B, B:] = torch.eye(B, dtype=torch.bool, device=z.device)
        pos_mask[B:, :B] = torch.eye(B, dtype=torch.bool, device=z.device)
        neg_sim = sim_raw[~self_mask & ~pos_mask].mean().item()

    # ── Loss ────────────────────────────────────────────────────────────
    sim = sim_raw / temperature
    self_mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))

    labels = (torch.arange(2 * B, device=z.device) + B) % (2 * B)

    return F.cross_entropy(sim, labels), pos_sim, neg_sim


# ---------------------------------------------------------------------------
# Cross-GPU negative gathering
# ---------------------------------------------------------------------------


def _all_gather_with_grad(
    z_a: torch.Tensor,  # (B, D) — local embeddings, view A
    z_b: torch.Tensor,  # (B, D) — local embeddings, view B
    stroke_idx: torch.Tensor,  # (B,)   — local stroke type labels
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All-gather embeddings across processes to form global negative pool.

    Remote slices are stop-grad; the local slice retains the gradient so
    that backward only touches the local model parameters. This is the
    standard SimCLR multi-GPU trick: each GPU contributes its own local
    batch as negatives for every other GPU without extra backward cost.

    Falls through with the original tensors when not in a distributed run.
    """

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return z_a, z_b, stroke_idx

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    gathered_z_a = [torch.zeros_like(z_a) for _ in range(world_size)]
    gathered_z_b = [torch.zeros_like(z_b) for _ in range(world_size)]
    gathered_idx = [torch.zeros_like(stroke_idx) for _ in range(world_size)]

    dist.all_gather(gathered_z_a, z_a.contiguous())
    dist.all_gather(gathered_z_b, z_b.contiguous())
    dist.all_gather(gathered_idx, stroke_idx.contiguous())

    # Restore gradient flow through the local slice only.
    gathered_z_a[rank] = z_a
    gathered_z_b[rank] = z_b

    return (
        torch.cat(gathered_z_a, dim=0),
        torch.cat(gathered_z_b, dim=0),
        torch.cat(gathered_idx, dim=0),
    )


# ---------------------------------------------------------------------------
# Pre-pool image-embedder probe
# ---------------------------------------------------------------------------

@torch.no_grad()
def _pre_pool_similarity(
    image_embedder: nn.Module,
    latents_a: torch.Tensor,     # (B, E, C, H, W)
    latents_b: torch.Tensor,     # (B, E, C, H, W)
    stroke_idx: torch.Tensor,    # (B,)
) -> tuple[float, float]:
    """Cosine similarity between mean-pooled image-embedder outputs.

    Probes whether the image embedder *alone* separates stroke classes before
    the example_learner sees the tokens. Mean-pool over patches is the "dumb
    baseline" pooling; if within-class sim ≫ across-class sim here, the
    example_learner is not bottlenecked by the image embedder. If within-class
    and across-class are close, a richer image encoder (e.g. ConvStem or a full
    conv encoder with auxiliary reconstruction) is potentially worth adding.

    Computed on the local batch only; per-process averages are reduced across
    GPUs by the caller. Mean-pooling makes this the semantically-dumbest
    possible read-out so any signal is a lower bound on what the embedder
    preserves.

    Each example inherits the batch's stroke_idx; view A and view B are
    concatenated so the effective sample size is 2 · B · E.

    Returns (pos_sim, neg_sim) as Python floats.
    """
    B, E = latents_a.shape[:2]

    flat = torch.cat([latents_a, latents_b], dim=0).flatten(0, 1)  # (2BE, C, H, W)
    tokens = image_embedder(flat)                                  # (2BE, N, D)
    emb = F.normalize(tokens.mean(dim=1), dim=-1)                  # (2BE, D)

    # stroke_idx -> [s0]*E, [s1]*E, ..., [s_{B-1}]*E, repeated for both views.
    labels = stroke_idx.repeat_interleave(E).repeat(2)             # (2BE,)

    sim = emb @ emb.T                                              # (2BE, 2BE)
    self_mask = torch.eye(emb.shape[0], dtype=torch.bool, device=emb.device)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~self_mask
    neg_mask = ~self_mask & ~pos_mask
    pos_sim = sim[pos_mask].mean().item() if pos_mask.any() else 0.0
    neg_sim = sim[neg_mask].mean().item() if neg_mask.any() else 0.0
    return pos_sim, neg_sim


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

_METRIC_KEYS = (
    "loss", "loss_contrastive", "loss_recon",
    "pos_sim", "neg_sim",
    "img_pos_sim", "img_neg_sim",
)


def _contrastive_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    stroke_idx: torch.Tensor,
    temperature: float,
    loss_type: str,
) -> tuple[torch.Tensor, float, float]:
    if loss_type == "supcon":
        return supcon_loss(z_a, z_b, stroke_idx, temperature)
    return nt_xent_loss(z_a, z_b, temperature)


def train_epoch(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    temperature: float,
    lambda_recon: float,
    loss_type: str = "supcon",
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one training epoch.

    The objective per step is
        loss = contrastive(z_a, z_b, stroke_idx)
             + lambda_recon * 0.5 * (MSE(renderer(p_b, z_a), l_b)
                                   + MSE(renderer(p_a, z_b), l_a))

    Contrastive is computed on the globally-gathered embedding set (to preserve
    single-GPU equivalence of the negative pool), while reconstruction uses the
    local z's only — each GPU reconstructs its own view-B / view-A targets.

    Returns a dict with per-epoch averages of:
        loss, loss_contrastive, loss_recon, pos_sim, neg_sim
    """
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.train()

    totals = {k: 0.0 for k in _METRIC_KEYS}

    for batch in dataloader:
        stroke_idx, va_latents, va_params, vb_latents, vb_params = batch
        stroke_idx = stroke_idx.to(device)
        va_latents = va_latents.to(device)
        va_params  = va_params.to(device)
        vb_latents = vb_latents.to(device)
        vb_params  = vb_params.to(device)

        optimizer.zero_grad()

        z_a = _embed_view(stroke_embedder, image_embedder, example_learner,
                          va_latents, va_params)
        z_b = _embed_view(stroke_embedder, image_embedder, example_learner,
                          vb_latents, vb_params)

        # Cross-view reconstruction uses LOCAL z's only.
        pred_b, gt_b = _reconstruct_cross_view(stroke_embedder, renderer,
                                               z_a, vb_params, vb_latents)
        pred_a, gt_a = _reconstruct_cross_view(stroke_embedder, renderer,
                                               z_b, va_params, va_latents)
        loss_recon = 0.5 * (F.mse_loss(pred_b, gt_b) + F.mse_loss(pred_a, gt_a))

        # Contrastive loss on globally-gathered embeddings.
        z_a_g, z_b_g, stroke_idx_g = _all_gather_with_grad(z_a, z_b, stroke_idx)
        loss_c, pos_sim, neg_sim = _contrastive_loss(
            z_a_g, z_b_g, stroke_idx_g, temperature, loss_type
        )

        # Pre-pool image-embedder probe (bottleneck diagnostic, local batch).
        img_pos_sim, img_neg_sim = _pre_pool_similarity(
            image_embedder, va_latents, vb_latents, stroke_idx,
        )

        loss = loss_c + lambda_recon * loss_recon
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

        totals["loss"]             += loss.item()
        totals["loss_contrastive"] += loss_c.item()
        totals["loss_recon"]       += loss_recon.item()
        totals["pos_sim"]          += pos_sim
        totals["neg_sim"]          += neg_sim
        totals["img_pos_sim"]      += img_pos_sim
        totals["img_neg_sim"]      += img_neg_sim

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
    lambda_recon: float,
    loss_type: str = "supcon",
) -> dict[str, float]:
    """Compute mean losses + similarity diagnostics over all batches.

    Mirrors train_epoch but without any backward / optimizer step. Returns
    a dict with the same keys.
    """
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.eval()

    totals = {k: 0.0 for k in _METRIC_KEYS}

    for batch in dataloader:
        stroke_idx, va_latents, va_params, vb_latents, vb_params = batch
        stroke_idx = stroke_idx.to(device)
        va_latents = va_latents.to(device)
        va_params  = va_params.to(device)
        vb_latents = vb_latents.to(device)
        vb_params  = vb_params.to(device)

        z_a = _embed_view(stroke_embedder, image_embedder, example_learner,
                          va_latents, va_params)
        z_b = _embed_view(stroke_embedder, image_embedder, example_learner,
                          vb_latents, vb_params)

        pred_b, gt_b = _reconstruct_cross_view(stroke_embedder, renderer,
                                               z_a, vb_params, vb_latents)
        pred_a, gt_a = _reconstruct_cross_view(stroke_embedder, renderer,
                                               z_b, va_params, va_latents)
        loss_recon = 0.5 * (F.mse_loss(pred_b, gt_b) + F.mse_loss(pred_a, gt_a))

        z_a_g, z_b_g, stroke_idx_g = _all_gather_with_grad(z_a, z_b, stroke_idx)
        loss_c, pos_sim, neg_sim = _contrastive_loss(
            z_a_g, z_b_g, stroke_idx_g, temperature, loss_type
        )

        img_pos_sim, img_neg_sim = _pre_pool_similarity(
            image_embedder, va_latents, vb_latents, stroke_idx,
        )

        loss = loss_c + lambda_recon * loss_recon

        totals["loss"]             += loss.item()
        totals["loss_contrastive"] += loss_c.item()
        totals["loss_recon"]       += loss_recon.item()
        totals["pos_sim"]          += pos_sim
        totals["neg_sim"]          += neg_sim
        totals["img_pos_sim"]      += img_pos_sim
        totals["img_neg_sim"]      += img_neg_sim

    n = len(dataloader)
    return {k: v / n for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Similarity grid visualisation
# ---------------------------------------------------------------------------

def similarity_grid_figure(
    sim: np.ndarray,      # (R, C) cosine-similarity matrix
    labels: list[str],    # K tick labels (shared for rows=view A, cols=view B)
    title: str = "Cosine similarity",
) -> Figure:
    """Render a cosine-similarity matrix as a labelled heatmap.

    Rows correspond to view-A embeddings and columns to view-B embeddings,
    so the diagonal is the positive-pair similarity for each stroke type.

    Args:
        sim:    (K, K) numpy array of cosine similarities in [-1, 1].
        labels: Tick labels for stroke types (applied to both axes).
        title:  Figure title.

    Returns:
        A matplotlib Figure.  The caller is responsible for closing it
        (``plt.close(fig)``) after use.
    """
    N = len(labels)
    fig = Figure(figsize=(max(4, N * 0.9), max(4, N * 0.9)))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(sim, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("view B", fontsize=9)
    ax.set_ylabel("view A", fontsize=9)
    for i in range(N):
        for j in range(N):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center",
                    fontsize=6, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    fig.tight_layout()
    return fig


@torch.no_grad()
def sample_eval_views(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    dataset,                # ContrastiveDataset
    device: torch.device,
    seed: int = 0,
) -> dict[str, Any]:
    """Sample one (view_a, view_b) pair per stroke type and embed both views.

    Uses ``dataset.sample_by_stroke_idx`` so the sampled pair is deterministic
    given ``seed``; call with the same seed across epochs to keep the same
    evaluation pair throughout a run.

    Returns a dict with keys:
        labels:     list[str]              — K stroke names
        va_latents: (K, E, C, H, W) tensor on ``device``
        va_params:  (K, E, P, 4)           on ``device``
        vb_latents: (K, E, C, H, W)        on ``device``
        vb_params:  (K, E, P, 4)           on ``device``
        z_a:        (K, cond_dim)          — raw (un-normalised) embeddings
        z_b:        (K, cond_dim)

    The raw latents and parameters are retained so downstream visualisation
    (e.g. reconstruction grid) can reuse them without re-sampling.
    """
    for m in [stroke_embedder, image_embedder, example_learner]:
        m.eval()

    va_lat_list, va_par_list = [], []
    vb_lat_list, vb_par_list = [], []
    labels: list[str] = []

    for k, ds in enumerate(dataset.config.stroke_datasets):
        va_lat, va_par, vb_lat, vb_par = dataset.sample_by_stroke_idx(k, seed=seed)
        va_lat_list.append(va_lat.to(device))
        va_par_list.append(va_par.to(device))
        vb_lat_list.append(vb_lat.to(device))
        vb_par_list.append(vb_par.to(device))
        labels.append(ds.config.stroke_name)

    va_latents = torch.stack(va_lat_list, dim=0)  # (K, E, C, H, W)
    va_params  = torch.stack(va_par_list, dim=0)  # (K, E, P, 4)
    vb_latents = torch.stack(vb_lat_list, dim=0)
    vb_params  = torch.stack(vb_par_list, dim=0)

    z_a = _embed_view(stroke_embedder, image_embedder, example_learner,
                      va_latents, va_params)   # (K, D)
    z_b = _embed_view(stroke_embedder, image_embedder, example_learner,
                      vb_latents, vb_params)   # (K, D)

    return {
        "labels":     labels,
        "va_latents": va_latents,
        "va_params":  va_params,
        "vb_latents": vb_latents,
        "vb_params":  vb_params,
        "z_a":        z_a,
        "z_b":        z_b,
    }


def embed_similarity_matrix(
    eval_views: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    """Compute a (K, K) cosine-similarity matrix from pre-sampled views.

    Rows are view-A embeddings, columns are view-B embeddings, so the diagonal
    holds positive-pair similarities and off-diagonal entries are cross-type
    (negative) similarities.
    """
    za = F.normalize(eval_views["z_a"], dim=1)   # (K, D)
    zb = F.normalize(eval_views["z_b"], dim=1)   # (K, D)
    sim = (za @ zb.T).detach().cpu().numpy()     # (K, K)
    return sim, list(eval_views["labels"])


# ---------------------------------------------------------------------------
# Reconstruction grid visualisation
# ---------------------------------------------------------------------------

@torch.no_grad()
def reconstruction_grid_figure(
    stroke_embedder: nn.Module,
    renderer: nn.Module,
    vae: Any,
    eval_views: dict[str, Any],
    title: str = "Cross-view reconstruction",
) -> Figure:
    """Build a 2×K figure of originals (top) vs reconstructions (bottom).

    For each stroke type k we use view-A's conditioning vector ``z_a[k]`` to
    reconstruct the first example of view B (``vb_latents[k, 0]``). The pair
    is deterministic given the seed used when the ``eval_views`` dict was
    produced, so the same images appear across epochs.
    """
    for m in [stroke_embedder, renderer]:
        m.eval()

    labels     = eval_views["labels"]
    z_a        = eval_views["z_a"]          # (K, D)
    vb_latents = eval_views["vb_latents"]   # (K, E, C, H, W)
    vb_params  = eval_views["vb_params"]    # (K, E, P, 4)

    # Use the first example of view B per stroke type as the recon target.
    target_lat = vb_latents[:, 0]            # (K, C, H, W)
    target_par = vb_params[:, 0]             # (K, P, 4)

    stroke_tokens = stroke_embedder(target_par)       # (K, T, D)
    pred_lat = renderer(stroke_tokens, cond=z_a)      # (K, C, H, W)

    # Decode via VAE to RGB in [0, 1].
    gt_rgb   = vae_decode(vae, target_lat).detach().cpu().clamp(0, 1)  # (K, 3, H, W)
    pred_rgb = vae_decode(vae, pred_lat).detach().cpu().clamp(0, 1)    # (K, 3, H, W)
    gt_np   = gt_rgb.permute(0, 2, 3, 1).numpy()     # (K, H, W, 3)
    pred_np = pred_rgb.permute(0, 2, 3, 1).numpy()

    K = len(labels)
    fig = Figure(figsize=(max(4, K * 1.6), 3.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, K, squeeze=False)

    for k in range(K):
        ax_gt   = axes[0, k]
        ax_pred = axes[1, k]
        ax_gt.imshow(gt_np[k])
        ax_pred.imshow(pred_np[k])
        ax_gt.set_title(labels[k], fontsize=8)
        for ax in (ax_gt, ax_pred):
            ax.set_xticks([])
            ax.set_yticks([])

    axes[0, 0].set_ylabel("original", fontsize=9)
    axes[1, 0].set_ylabel("recon", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
