import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch.utils.data import DataLoader

import wandb
from src.example_learning_v2 import ExampleLearner, build_example_learner
from src.strokes_v2 import (
    ImageEmbedder,
    StrokeDataset,
    StrokeEmbedder,
    build_stroke_embedder,
    get_image_embedder_class,
)

from .config import ContrastiveConfig
from .dataset import ContrastiveDataset, ContrastiveDatasetConfig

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
) -> tuple[StrokeEmbedder, ImageEmbedder, ExampleLearner]:
    """Build all three models from config with randomly initialised weights.

    Injected fields (not required in the user-facing config dicts):
      stroke_embedder : num_stroke_params — from first stroke dataset's num_params
    """
    ref_ds = stroke_datasets[0]
    num_stroke_params = ref_ds.num_params
    latent_image_size = ref_ds.config.image_size // 8   # VAE latent spatial size
    latent_channels   = 4                               # SD VAE always 4-channel

    # ── Stroke embedder ──
    stroke_emb = build_stroke_embedder(
        {**cfg.stroke_embedder, "num_stroke_params": num_stroke_params}
    ).to(device)

    # ── Image embedder (inject dataset-derived spatial dims) ──
    embedder_cls, embedder_config_cls = get_image_embedder_class(cfg.image_embedder["type"])
    image_emb = embedder_cls(embedder_config_cls(**{
        "image_size":     latent_image_size,
        "image_channels": latent_channels,
        **cfg.image_embedder,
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

    se_p = sum(p.numel() for p in stroke_emb.parameters())
    ie_p = sum(p.numel() for p in image_emb.parameters())
    el_p = sum(p.numel() for p in learner.parameters())
    logger.info(
        f"StrokeEmbedder ({type(stroke_emb).__name__}): {se_p:,} | "
        f"ImageEmbedder ({type(image_emb).__name__}): {ie_p:,} | "
        f"ExampleLearner ({type(learner).__name__}): {el_p:,}"
    )
    return stroke_emb, image_emb, learner


# ---------------------------------------------------------------------------
# Optimizer and scheduler
# ---------------------------------------------------------------------------

def make_optimizer_scheduler(
    cfg: ContrastiveConfig,
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
) -> tuple[torch.optim.Optimizer, Any]:
    t = cfg.training
    optimizer = torch.optim.AdamW(
        [
            {"params": stroke_embedder.parameters(), "lr": t.lr_stroke_embedder},
            {"params": image_embedder.parameters(),  "lr": t.lr_image_embedder},
            {"params": example_learner.parameters(), "lr": t.lr_example_learner},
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
# Train / evaluate
# ---------------------------------------------------------------------------

def train_epoch(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    temperature: float,
    loss_type: str = "supcon",
    grad_clip: float = 1.0,
) -> tuple[float, float, float]:
    """Run one training epoch.

    Returns:
        (avg_loss, avg_pos_sim, avg_neg_sim)
    """
    for m in [stroke_embedder, image_embedder, example_learner]:
        m.train()

    total_loss = total_pos_sim = total_neg_sim = 0.0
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

        z_a, z_b, stroke_idx = _all_gather_with_grad(z_a, z_b, stroke_idx)

        if loss_type == "supcon":
            loss, pos_sim, neg_sim = supcon_loss(z_a, z_b, stroke_idx, temperature)
        else:
            loss, pos_sim, neg_sim = nt_xent_loss(z_a, z_b, temperature)
        loss.backward()

        if grad_clip > 0:
            all_params = (
                list(stroke_embedder.parameters()) +
                list(image_embedder.parameters()) +
                list(example_learner.parameters())
            )
            torch.nn.utils.clip_grad_norm_(all_params, grad_clip)

        optimizer.step()
        total_loss    += loss.item()
        total_pos_sim += pos_sim
        total_neg_sim += neg_sim

    n = len(dataloader)
    return total_loss / n, total_pos_sim / n, total_neg_sim / n


@torch.no_grad()
def evaluate(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    temperature: float,
    loss_type: str = "supcon",
) -> tuple[float, float, float]:
    """Compute mean contrastive loss and similarity diagnostics over all batches.

    Returns:
        (avg_loss, avg_pos_sim, avg_neg_sim)
    """
    for m in [stroke_embedder, image_embedder, example_learner]:
        m.eval()

    total_loss = total_pos_sim = total_neg_sim = 0.0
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

        z_a, z_b, stroke_idx = _all_gather_with_grad(z_a, z_b, stroke_idx)

        if loss_type == "supcon":
            loss, pos_sim, neg_sim = supcon_loss(z_a, z_b, stroke_idx, temperature)
        else:
            loss, pos_sim, neg_sim = nt_xent_loss(z_a, z_b, temperature)
        total_loss    += loss.item()
        total_pos_sim += pos_sim
        total_neg_sim += neg_sim

    n = len(dataloader)
    return total_loss / n, total_pos_sim / n, total_neg_sim / n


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
def embed_similarity_matrix(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    dataset,                # ContrastiveDataset
    device: torch.device,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Sample one (view_a, view_b) pair per stroke type and compute the
    (K, K) cosine-similarity matrix of view-A rows against view-B columns.

    The diagonal holds positive-pair similarities; off-diagonal entries are
    cross-type (negative) similarities.

    Returns:
        sim:    (K, K) numpy array of cosine similarities, rows=view A, cols=view B.
        labels: K tick labels, one per stroke type.
    """
    for m in [stroke_embedder, image_embedder, example_learner]:
        m.eval()

    z_as: list[torch.Tensor] = []
    z_bs: list[torch.Tensor] = []
    labels: list[str] = []

    for k, ds in enumerate(dataset.config.stroke_datasets):
        va_lat, va_par, vb_lat, vb_par = dataset.sample_by_stroke_idx(k, seed=seed)
        z_a = _embed_view(
            stroke_embedder, image_embedder, example_learner,
            va_lat.unsqueeze(0).to(device),
            va_par.unsqueeze(0).to(device),
        ).squeeze(0)
        z_b = _embed_view(
            stroke_embedder, image_embedder, example_learner,
            vb_lat.unsqueeze(0).to(device),
            vb_par.unsqueeze(0).to(device),
        ).squeeze(0)
        z_as.append(z_a)
        z_bs.append(z_b)
        labels.append(ds.config.stroke_name)

    za = F.normalize(torch.stack(z_as, dim=0), dim=1)  # (K, D)
    zb = F.normalize(torch.stack(z_bs, dim=0), dim=1)  # (K, D)
    sim = (za @ zb.T).cpu().numpy()                    # (K, K)
    return sim, labels
