import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    StrokeEmbedder,
    build_stroke_embedder,
    get_image_embedder_class,
    vae_decode,
)
from src.strokes_v2.stroke_dataset import StrokeDataset

from .config import ContrastiveConfig
from .dataset import ContrastiveDataset, ContrastiveDatasetConfig

LATENT_CHANNELS = 4  # SD VAE always has 4 channels

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _load_datasets_parallel(
    dirs: list[str],
    entries,
    logger: logging.Logger,
) -> list[StrokeDataset]:
    """Load multiple StrokeDatasets concurrently using threads.

    File I/O and npz decompression release the GIL, so threads give real
    parallelism here.  Results are returned in the same order as ``dirs``.
    """
    cpu = torch.device("cpu")
    results: list[StrokeDataset | None] = [None] * len(dirs)

    def _load(i: int, d: str, entry) -> tuple[int, StrokeDataset]:
        return i, StrokeDataset.load_from_dir(
            Path(d), logger=logger, device=cpu, mode="latents",
            max_examples=entry.max_examples,
        )

    with ThreadPoolExecutor(max_workers=min(len(dirs), 8)) as pool:
        futures = {pool.submit(_load, i, d, e): i for i, (d, e) in enumerate(zip(dirs, entries))}
        for fut in as_completed(futures):
            i, ds = fut.result()
            results[i] = ds

    return results  # type: ignore[return-value]


def _split_range(ds: StrokeDataset, frac: float) -> tuple[tuple[int, int], tuple[int, int]]:
    """Train/test range over the example axis for one stroke dataset.

    Both splits see every variant of the dataset; they differ only in which
    example indices within each variant are in-scope.  Train-vs-unseen
    separation is the job of a separate ``unseen_strokes`` loader — this
    helper only partitions the training-stroke pool.
    """
    E = ds.examples_per_variant
    n_train = max(1, int(E * frac))
    n_train = min(n_train, E - 1)  # keep >=1 example for the test split
    return (0, n_train), (n_train, E)


def setup_datasets(
    cfg: ContrastiveConfig,
    logger: logging.Logger,
    device: torch.device,
    batch_size: int | None = None,
    seed_hash: int | None = None,
) -> tuple[ContrastiveDataset, DataLoader, DataLoader]:
    """Load stroke datasets and build separate train/test ContrastiveDataLoaders.

    ``seed_hash`` should be set to ``accelerator.process_index`` in multi-GPU
    runs so that each process generates distinct data for the same item
    indices.

    Stroke datasets are kept on CPU so that DataLoader workers can sample in
    parallel without touching CUDA (forked workers can't easily share a CUDA
    context), and so that the per-step H→D transfer is a single pinned async
    copy rather than many tiny implicit index-tensor transfers.
    """
    stroke_datasets = _load_datasets_parallel(cfg.stroke_dataset_dirs, cfg.strokes, logger)

    frac = cfg.training.stroke_train_fraction
    train_ranges: list[tuple[int, int]] = []
    test_ranges: list[tuple[int, int]] = []
    for i, ds in enumerate(stroke_datasets):
        tr, te = _split_range(ds, frac)
        train_ranges.append(tr)
        test_ranges.append(te)
        logger.info(
            f"  stroke_datasets[{i}] ({ds.config.name}): "
            f"K={ds.config.num_variants}, E={ds.examples_per_variant} | "
            f"{tr[1] - tr[0]} train / {te[1] - te[0]} test examples per variant "
            f"(fraction={frac})"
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

    bs      = batch_size if batch_size is not None else cfg.training.batch_size
    eval_bs = cfg.training.eval_batch_size if cfg.training.eval_batch_size is not None else bs
    nw = cfg.training.num_workers
    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        pin_memory=(nw > 0),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_bs,
        drop_last=True,
        num_workers=nw,
        pin_memory=(nw > 0),
    )
    return train_dataset, train_loader, test_loader


def setup_unseen_loader(
    cfg: ContrastiveConfig,
    logger: logging.Logger,
    device: torch.device,
    batch_size: int | None = None,
) -> tuple["ContrastiveDataset | None", "DataLoader | None"]:
    """Build an evaluation dataset + DataLoader for unseen variants.

    Returns ``(None, None)`` when no unseen variants are configured.  A single
    contrastive group is allowed via ``allow_single_type=True`` — within-batch
    contrastive negatives are degenerate in that case, but the cross-pool
    metric (``unseen_neg_sim_vs_train``) and the unseen row of the
    rectangular sim grid remain meaningful.
    """
    if not cfg.unseen_stroke_dataset_dirs:
        return None, None

    unseen_datasets = _load_datasets_parallel(cfg.unseen_stroke_dataset_dirs, cfg.unseen_strokes, logger)
    total_groups = sum(ds.config.num_variants for ds in unseen_datasets)
    if total_groups < 2:
        logger.warning(
            "unseen_strokes has only %d contrastive group(s) — "
            "within-batch unseen_neg_sim will be 0; cross-pool "
            "unseen_neg_sim_vs_train is still computed.",
            total_groups,
        )

    unseen_weights = cfg.unseen_stroke_weights if cfg.unseen_stroke_weights else None
    dataset_cfg = ContrastiveDatasetConfig(
        stroke_datasets=unseen_datasets,
        num_examples=cfg.num_examples,
        max_num_params=cfg.max_num_params,
        length=cfg.training.test_size,
        seed=cfg.dataset_seed,
        augments=cfg.augments,
        stroke_weights=unseen_weights,
        allow_single_type=True,
    )
    unseen_dataset = ContrastiveDataset(dataset_cfg, logger=logger)
    eval_bs = cfg.training.eval_batch_size if cfg.training.eval_batch_size is not None else cfg.training.batch_size
    nw = cfg.training.num_workers
    unseen_loader = DataLoader(
        unseen_dataset,
        batch_size=eval_bs,
        drop_last=True,
        num_workers=nw,
        pin_memory=(nw > 0),
    )
    return unseen_dataset, unseen_loader


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def setup_models(
    cfg: ContrastiveConfig,
    stroke_datasets: list[StrokeDataset],
    logger: logging.Logger,
    device: torch.device,
) -> tuple[StrokeEmbedder, ImageEmbedder, ExampleLearner, StrokeRenderer]:
    """Set up all four models, loading from checkpoints or building from config.

    Each module independently uses its ``<module>_checkpoint`` field when
    set (``StrokeEmbedder.load`` / ``ImageEmbedder.load`` / ``ExampleLearner.load``
    / ``StrokeRenderer.load``) and is validated against the global config;
    otherwise it is built from scratch with dataset-derived fields injected
    (``num_stroke_params``, latent ``image_size`` / ``image_channels``,
    ``num_stroke_tokens``, ``cond_dim``).  ``stroke_renderer_checkpoint``
    additionally accepts unconditioned (stroke_rendering_v2) checkpoints
    via ``from_unconditioned`` weight surgery.
    """
    ref_ds = stroke_datasets[0]

    stroke_emb = _setup_stroke_embedder(cfg, ref_ds, device)
    image_emb  = _setup_image_embedder(cfg, ref_ds, device)
    learner    = _setup_example_learner(cfg, device)
    renderer   = _setup_stroke_renderer(cfg, stroke_emb, learner, ref_ds, device)

    # ── Cross-model dimension consistency check ──
    stroke_dim = stroke_emb.embedding_dim()
    image_dim  = image_emb.config.embedding_dim
    hidden_dim = learner.config.hidden_size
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

    def _p(m: torch.nn.Module) -> str:
        return f"{sum(p.numel() for p in m.parameters()):,}"
    logger.info(
        f"StrokeEmbedder ({type(stroke_emb).__name__}): {_p(stroke_emb)} | "
        f"ImageEmbedder ({type(image_emb).__name__}): {_p(image_emb)} | "
        f"ExampleLearner ({type(learner).__name__}): {_p(learner)} | "
        f"Renderer ({type(renderer).__name__}): {_p(renderer)}"
    )
    return stroke_emb, image_emb, learner, renderer


def _check(errors: list[str], condition: bool, msg: str) -> None:
    if not condition:
        errors.append(msg)


def _setup_stroke_embedder(
    cfg: ContrastiveConfig,
    ref_ds: StrokeDataset,
    device: torch.device,
) -> StrokeEmbedder:
    if cfg.stroke_embedder_checkpoint is not None:
        embedder = StrokeEmbedder.load(
            Path(cfg.stroke_embedder_checkpoint), device=device,
        )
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
    cfg: ContrastiveConfig,
    ref_ds: StrokeDataset,
    device: torch.device,
) -> ImageEmbedder:
    expected_size = ref_ds.config.image_size // 8
    if cfg.image_embedder_checkpoint is not None:
        embedder = ImageEmbedder.load(
            Path(cfg.image_embedder_checkpoint), device=device,
        )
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
        "image_size":     expected_size,
        "image_channels": LATENT_CHANNELS,
    })).to(device)


def _setup_example_learner(
    cfg: ContrastiveConfig,
    device: torch.device,
) -> ExampleLearner:
    if cfg.example_learner_checkpoint is not None:
        learner = ExampleLearner.load(
            Path(cfg.example_learner_checkpoint), device=device,
        )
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
    return build_example_learner(
        {**cfg.example_learner, "num_examples": cfg.num_examples}
    ).to(device)


def _setup_stroke_renderer(
    cfg: ContrastiveConfig,
    stroke_emb: StrokeEmbedder,
    learner: ExampleLearner,
    ref_ds: StrokeDataset,
    device: torch.device,
) -> StrokeRenderer:
    cond_dim = learner.config.cond_dim
    expected_size = ref_ds.config.image_size // 8
    if cfg.stroke_renderer_checkpoint is not None:
        renderer = StrokeRenderer.load(
            Path(cfg.stroke_renderer_checkpoint), device=device,
        )
        if renderer.config.cond_dim is None:
            # Unconditioned checkpoint (stroke_rendering_v2): apply weight
            # surgery to fold in a fresh conditioning path of the right dim.
            renderer = type(renderer).from_unconditioned(
                config=renderer.config,
                cond_dim=cond_dim,
                state_dict=renderer.state_dict(),
            )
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
        "embedding_dim":     stroke_emb.embedding_dim(),
        "image_size":        expected_size,
        "image_channels":    LATENT_CHANNELS,
        "num_stroke_tokens": stroke_emb.num_tokens(),
        "cond_dim":          cond_dim,
    }).to(device)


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
    return_prefix_embeddings: bool = False,
) -> torch.Tensor:           # (B, cond_dim) or (B, E, cond_dim)
    """Embed one view (a set of examples) into a stroke program vector.

    With ``return_prefix_embeddings=True`` the output grows an E axis:
    ``out[:, k-1]`` is the program embedding from the first ``k`` examples.
    Used by the variable-prefix training path (Proposal 3).
    """
    B, E = latents.shape[:2]
    img_tokens = image_embedder(latents.flatten(0, 1)).unflatten(0, (B, E))
    ex_tokens  = stroke_embedder(params.flatten(0, 1)).unflatten(0, (B, E))
    return example_learner(
        img_tokens, ex_tokens,
        return_prefix_embeddings=return_prefix_embeddings,
    )


def _reconstruct_cross_view(
    stroke_embedder: nn.Module,
    renderer: nn.Module,
    cond: torch.Tensor,  # (B, cond_dim) or (B, E, cond_dim) — from the OTHER view
    target_params: torch.Tensor,  # (B, E, P, 4) — params of the view being reconstructed
    target_latents: torch.Tensor,  # (B, E, C, H, W) — ground-truth latents to match
    subsample_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render latents for every example in ``target_params`` using ``cond``.

    Two cond shapes are supported:

    * ``(B, cond_dim)`` — the default.  One program vector conditions all E
      target renderings per batch element (broadcast over the E axis).
    * ``(B, E, cond_dim)`` — variable-prefix mode.  The k-th target
      example is conditioned on ``cond[:, k]`` (the prefix-(k+1)
      embedding), enforcing the "render target k from the prefix that
      has seen k+1 examples" pairing.  Same total render count (B*E)
      in both modes.

    Returns predicted and ground-truth latents flattened to (k, C, H, W)
    so the caller can pass them straight to F.mse_loss.

    If ``subsample_k`` is provided and smaller than B*E, a uniform random
    subset of size ``subsample_k`` is drawn from the flattened (B*E) axis
    and only those rendering tasks are executed.
    """
    B, E = target_latents.shape[:2]
    total = B * E
    params_flat = target_params.flatten(0, 1)  # (B*E, P, 4)
    latents_flat = target_latents.flatten(0, 1)  # (B*E, C, H, W)
    if cond.ndim == 3:
        cond_flat = cond.flatten(0, 1)                                 # (B*E, D)
    else:
        cond_flat = cond.unsqueeze(1).expand(-1, E, -1).flatten(0, 1)  # (B*E, D)

    if subsample_k is not None and subsample_k < total:
        idx = torch.randperm(total, device=cond.device)[:subsample_k]
        params_flat = params_flat[idx]
        latents_flat = latents_flat[idx]
        cond_flat = cond_flat[idx]

    stroke_tokens = stroke_embedder(params_flat)  # (k, T, D)
    pred = renderer(stroke_tokens, cond=cond_flat)  # (k, C, H, W)
    return pred, latents_flat


def _row_col_valid(
    contrastive_mask: torch.Tensor | None,
    B: int,
    device: torch.device,
    recon_as_negatives: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive per-sample (2B,) row/column validity masks from a (B,) mask.

    * ``row_valid`` — who can anchor a contrastive row (always contrastive-only).
    * ``col_valid`` — who appears as a softmax candidate.  Under
      ``recon_as_negatives=True`` this is all-ones so recon columns survive
      as negatives for contrastive rows.
    """
    if contrastive_mask is None:
        ones = torch.ones(2 * B, dtype=torch.bool, device=device)
        return ones, ones
    doubled = torch.cat([contrastive_mask, contrastive_mask], dim=0)
    col_valid = (
        torch.ones(2 * B, dtype=torch.bool, device=device)
        if recon_as_negatives
        else doubled
    )
    return doubled, col_valid


def supcon_loss(
    z_a: torch.Tensor,          # (B, D) — embeddings for view A
    z_b: torch.Tensor,          # (B, D) — embeddings for view B
    stroke_idx: torch.Tensor,   # (B,)   — integer stroke type labels
    temperature: float,
    contrastive_mask: torch.Tensor | None = None,  # (B,) bool
    recon_as_negatives: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Supervised Contrastive Loss (Khosla et al., 2020).

    Concatenates both views into a single (2B, D) sequence and treats all
    embeddings that share the same stroke_idx as positives for each other.
    This eliminates false negatives that arise in NT-Xent when multiple items
    of the same stroke type happen to appear in the same batch.

    When ``contrastive_mask`` is provided, the loss is restricted along two
    independent axes:

      * rows (anchors): only contrastive samples can anchor a row.  Recon
        rows receive no gradient via supcon regardless of
        ``recon_as_negatives`` because same-label positives are all recon
        (so ``n_pos == 0`` → row zeroed).
      * columns (candidates):
          - ``recon_as_negatives=False`` (default): recon columns are
            dropped from the softmax denominator entirely — recon samples
            are invisible to the contrastive graph.
          - ``recon_as_negatives=True``: recon columns remain in the
            denominator as additional hard negatives for contrastive rows.
            Their embeddings still receive gradient through those rows'
            softmax paths.

    All branching is done with masked sums and ``clamp(min=1)`` on the
    denominators so the entire function is sync-free (no ``.item()`` / no
    ``if tensor.any()``).  Callers must treat ``pos_sim`` / ``neg_sim`` as
    device scalar tensors.

    Returns:
        loss:     scalar tensor (differentiable)
        pos_sim:  mean cosine similarity of positive pairs (device scalar, detached)
        neg_sim:  mean cosine similarity of negative pairs (device scalar, detached)
    """
    B = z_a.shape[0]
    z = F.normalize(torch.cat([z_a, z_b], dim=0), dim=1)   # (2B, D)
    labels = torch.cat([stroke_idx, stroke_idx], dim=0)     # (2B,)
    row_valid, col_valid = _row_col_valid(contrastive_mask, B, z.device, recon_as_negatives)

    sim_raw = z @ z.T   # (2B, 2B) raw cosine similarities

    self_mask  = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    valid_pair = row_valid.unsqueeze(1) & col_valid.unsqueeze(0)
    pos_mask   = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~self_mask & valid_pair
    neg_mask   = ~self_mask & ~pos_mask & valid_pair

    # ── Diagnostics ─────────────────────────────────────────────────────
    # Device-side masked means; no host sync.
    with torch.no_grad():
        pos_mask_f = pos_mask.float()
        neg_mask_f = neg_mask.float()
        pos_sim = (sim_raw * pos_mask_f).sum() / pos_mask_f.sum().clamp(min=1.0)
        neg_sim = (sim_raw * neg_mask_f).sum() / neg_mask_f.sum().clamp(min=1.0)

    # ── Loss ────────────────────────────────────────────────────────────
    sim = sim_raw / temperature
    # Candidates per row: non-self AND not masked out.
    candidate_mask = col_valid.unsqueeze(0) & ~self_mask
    log_denom = torch.logsumexp(sim.masked_fill(~candidate_mask, float("-inf")), dim=1)

    # log-prob of each positive: sim[i,p] - log_denom[i]
    log_prob = sim - log_denom.unsqueeze(1)   # (2B, 2B)

    # Mean log-prob over positives per row; rows with no positives contribute 0.
    n_pos_int = pos_mask.sum(dim=1)
    n_pos = n_pos_int.clamp(min=1)
    loss_per_row = -(log_prob * pos_mask).sum(dim=1) / n_pos

    # Only valid anchors with at least one positive contribute.  The
    # nan_to_num handles the (rare) case where a row has zero valid
    # candidates so log_denom = -inf → log_prob = +inf; in that case the
    # row's pos_mask is also empty (0 * inf = nan), so we sanitise to 0.
    row_weight = ((n_pos_int > 0) & row_valid).to(loss_per_row.dtype)
    loss_per_row = torch.nan_to_num(loss_per_row, nan=0.0, posinf=0.0, neginf=0.0)
    loss = (loss_per_row * row_weight).sum() / row_weight.sum().clamp(min=1.0)

    return loss, pos_sim, neg_sim


def nt_xent_loss(
    z_a: torch.Tensor,   # (B, D) — embeddings for view A
    z_b: torch.Tensor,   # (B, D) — embeddings for view B
    temperature: float,
    contrastive_mask: torch.Tensor | None = None,  # (B,) bool
    recon_as_negatives: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalised temperature-scaled cross-entropy loss (SimCLR / NT-Xent).

    For each of the B items the positive pair is the other view of the same
    stroke type (z_a[i] ↔ z_b[i]).  All 2(B-1) remaining embeddings in the
    concatenated batch are treated as negatives.

    ``contrastive_mask`` / ``recon_as_negatives`` follow the same semantics
    as in :func:`supcon_loss` — recon rows never anchor, and recon columns
    are either dropped (default) or retained as negatives.

    Diagnostics are computed via masked sums and returned as device scalar
    tensors so the function is fully sync-free.

    Returns:
        loss:     scalar tensor (differentiable)
        pos_sim:  mean cosine similarity of positive pairs (device scalar, detached)
        neg_sim:  mean cosine similarity of negative pairs (device scalar, detached)
    """
    B = z_a.shape[0]
    z = F.normalize(torch.cat([z_a, z_b], dim=0), dim=1)   # (2B, D)
    row_valid, col_valid = _row_col_valid(contrastive_mask, B, z.device, recon_as_negatives)

    sim_raw = z @ z.T       # (2B, 2B) — raw cosine similarities

    self_mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    pair_mask = torch.zeros(2 * B, 2 * B, dtype=torch.bool, device=z.device)
    pair_mask[:B, B:] = torch.eye(B, dtype=torch.bool, device=z.device)
    pair_mask[B:, :B] = torch.eye(B, dtype=torch.bool, device=z.device)
    valid_pair = row_valid.unsqueeze(1) & col_valid.unsqueeze(0)
    pos_mask = pair_mask & valid_pair
    neg_mask = ~self_mask & ~pair_mask & valid_pair

    # ── Diagnostics (no temperature, detached from graph) ──────────────
    with torch.no_grad():
        pos_mask_f = pos_mask.float()
        neg_mask_f = neg_mask.float()
        pos_sim = (sim_raw * pos_mask_f).sum() / pos_mask_f.sum().clamp(min=1.0)
        neg_sim = (sim_raw * neg_mask_f).sum() / neg_mask_f.sum().clamp(min=1.0)

    # ── Loss ────────────────────────────────────────────────────────────
    sim = sim_raw / temperature
    # Invalid columns are excluded from the softmax; self is already excluded.
    candidate_mask = col_valid.unsqueeze(0) & ~self_mask
    sim = sim.masked_fill(~candidate_mask, float("-inf"))

    labels = (torch.arange(2 * B, device=z.device) + B) % (2 * B)

    # Per-row loss so we can weight by ``row_valid`` without contaminating
    # the mean with rows whose positive candidate is masked out.
    per_row_loss = F.cross_entropy(sim, labels, reduction="none")
    per_row_loss = torch.nan_to_num(per_row_loss, nan=0.0, posinf=0.0, neginf=0.0)
    row_weight = row_valid.to(per_row_loss.dtype)
    loss = (per_row_loss * row_weight).sum() / row_weight.sum().clamp(min=1.0)

    return loss, pos_sim, neg_sim


# ---------------------------------------------------------------------------
# Cross-GPU negative gathering
# ---------------------------------------------------------------------------


def _all_gather_with_grad(
    z_a: torch.Tensor,  # (B, D) — local embeddings, view A
    z_b: torch.Tensor,  # (B, D) — local embeddings, view B
    stroke_idx: torch.Tensor,  # (B,)   — local stroke type labels
    contrastive_mask: torch.Tensor | None,  # (B,) bool or None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """All-gather embeddings across processes to form global negative pool.

    Remote slices are stop-grad; the local slice retains the gradient so
    that backward only touches the local model parameters. This is the
    standard SimCLR multi-GPU trick: each GPU contributes its own local
    batch as negatives for every other GPU without extra backward cost.

    Falls through with the original tensors when not in a distributed run.
    """

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return z_a, z_b, stroke_idx, contrastive_mask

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

    gathered_mask: torch.Tensor | None = None
    if contrastive_mask is not None:
        buf = [torch.zeros_like(contrastive_mask) for _ in range(world_size)]
        dist.all_gather(buf, contrastive_mask.contiguous())
        gathered_mask = torch.cat(buf, dim=0)

    return (
        torch.cat(gathered_z_a, dim=0),
        torch.cat(gathered_z_b, dim=0),
        torch.cat(gathered_idx, dim=0),
        gathered_mask,
    )


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

_METRIC_KEYS = (
    "loss",
    "loss_contrastive",
    "loss_recon",
    "pos_sim",
    "neg_sim",
)


def _contrastive_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    stroke_idx: torch.Tensor,
    temperature: float,
    loss_type: str,
    contrastive_mask: torch.Tensor | None = None,
    recon_as_negatives: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if loss_type == "supcon":
        return supcon_loss(
            z_a, z_b, stroke_idx, temperature, contrastive_mask, recon_as_negatives,
        )
    return nt_xent_loss(z_a, z_b, temperature, contrastive_mask, recon_as_negatives)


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
    lambda_recon: float,
    loss_type: str = "supcon",
    grad_clip: float = 1.0,
    renderer_subsample: float = 1.0,
    profiler: "torch.profiler.profile | None" = None,
    stroke_is_contrastive: torch.Tensor | None = None,  # (K,) bool on device
    recon_as_negatives: bool = False,
    variable_prefix: bool = False,
) -> dict[str, float]:
    """Run one training epoch.

    The objective per step is
        loss = lambda_contrastive * contrastive(z_a, z_b, stroke_idx)
             + lambda_recon       * MSE(renderer(p_b, z_a)[idx], l_b[idx])

    Reconstruction is unidirectional (a → b): view A produces the conditioning
    ``z_a`` and view B supplies the params/target latents that the renderer
    reconstructs.  The two views are i.i.d. draws from the same stroke pool
    (see ``ContrastiveDataset.__getitem__``) so alternating directions adds
    no information; always rendering one direction halves renderer compute.

    When ``renderer_subsample < 1.0`` a uniform random subset of
    ``k = int(renderer_subsample * B * E)`` of the B*E flattened render tasks
    is drawn per step; only those are fed to the renderer.  This further
    reduces renderer compute at the cost of gradient noise on renderer
    weights — gradient still flows to every encoder module through the
    contrastive term (which is unaffected by subsampling).

    Contrastive is computed on the globally-gathered embedding set (to preserve
    single-GPU equivalence of the negative pool); reconstruction uses the
    local z's only.

    If ``profiler`` is supplied, ``profiler.step()`` is called at the end of
    every iteration so the profiler's schedule can advance.  The caller is
    responsible for starting / stopping the profile context.

    Returns a dict with per-epoch averages of:
        loss, loss_contrastive, loss_recon, pos_sim, neg_sim
    """
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.train()

    # Accumulate metrics as device tensors so no host sync happens per step.
    # A single ``.item()`` per metric is done at the end of the epoch.
    totals = {k: torch.zeros((), device=device) for k in _METRIC_KEYS}

    for batch in dataloader:
        stroke_idx, va_latents, va_params, vb_latents, vb_params = batch
        # Datasets are CPU-resident; DataLoader returns pinned CPU tensors
        # (when num_workers > 0) so these are async H→D copies.
        stroke_idx = stroke_idx.to(device, non_blocking=True)
        va_latents = va_latents.to(device, non_blocking=True)
        va_params = va_params.to(device, non_blocking=True)
        vb_latents = vb_latents.to(device, non_blocking=True)
        vb_params = vb_params.to(device, non_blocking=True)

        optimizer.zero_grad()

        z_a = _embed_view(stroke_embedder, image_embedder, example_learner,
                          va_latents, va_params,
                          return_prefix_embeddings=variable_prefix)
        z_b = _embed_view(stroke_embedder, image_embedder, example_learner,
                          vb_latents, vb_params,
                          return_prefix_embeddings=variable_prefix)

        # Unidirectional cross-view reconstruction (a → b).  Uses LOCAL z's only.
        # Under variable_prefix, z_a is (B, E, D) and _reconstruct_cross_view
        # pairs prefix-k with target-k; otherwise z_a is (B, D) and the same
        # embedding broadcasts over all E targets.
        B, E = vb_latents.shape[:2]
        sub_k = int(renderer_subsample * B * E) if renderer_subsample < 1.0 else None
        pred_b, gt_b = _reconstruct_cross_view(
            stroke_embedder, renderer, z_a, vb_params, vb_latents,
            subsample_k=sub_k,
        )
        loss_recon = F.mse_loss(pred_b, gt_b)

        # Contrastive stays on the full-E embedding even under variable_prefix,
        # to isolate the intervention to the reconstruction pathway.  z[:, -1]
        # is bit-exact to the default single-pass forward.
        z_a_c = z_a[:, -1] if variable_prefix else z_a
        z_b_c = z_b[:, -1] if variable_prefix else z_b
        contrastive_mask = (
            stroke_is_contrastive[stroke_idx]
            if stroke_is_contrastive is not None else None
        )
        z_a_g, z_b_g, stroke_idx_g, mask_g = _all_gather_with_grad(
            z_a_c, z_b_c, stroke_idx, contrastive_mask,
        )
        loss_c, pos_sim, neg_sim = _contrastive_loss(
            z_a_g, z_b_g, stroke_idx_g, temperature, loss_type, mask_g,
            recon_as_negatives=recon_as_negatives,
        )

        loss = lambda_contrastive * loss_c + lambda_recon * loss_recon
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

        with torch.no_grad():
            totals["loss"]             += loss.detach()
            totals["loss_contrastive"] += loss_c.detach()
            totals["loss_recon"]       += loss_recon.detach()
            totals["pos_sim"]          += pos_sim
            totals["neg_sim"]          += neg_sim

        if profiler is not None:
            profiler.step()

    n = len(dataloader)
    return {k: (v / n).item() for k, v in totals.items()}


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
    lambda_recon: float,
    loss_type: str = "supcon",
    stroke_is_contrastive: torch.Tensor | None = None,  # (K,) bool on device
    recon_as_negatives: bool = False,
    variable_prefix: bool = False,
    return_per_item: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, torch.Tensor]]:
    """Compute mean losses + similarity diagnostics over all batches.

    Mirrors ``train_epoch`` but without any backward / optimizer step.  With
    ``variable_prefix=True`` the returned dict additionally contains per-
    prefix reconstruction keys ``loss_recon_k1 … loss_recon_k{E}`` alongside
    the scalar ``loss_recon`` (which equals the mean over the per-prefix
    values — same quantity the optimizer sees).  When the flag is off the
    returned dict is byte-identical to the pre-Proposal-3 output.

    When ``return_per_item=True`` also returns a second dict with the
    per-anchor reconstruction loss (mean over E, C, H, W) and the item's
    ``group_id``.  Shapes are ``(N_local,)`` where N_local is this rank's
    share of the eval set; the caller is responsible for any cross-rank
    gathering (e.g. ``accelerator.gather``).
    """
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.eval()

    totals = {k: torch.zeros((), device=device) for k in _METRIC_KEYS}
    # Per-prefix recon accumulator — lazily sized on first batch so callers
    # don't have to pass num_examples explicitly.
    per_k_recon: torch.Tensor | None = None

    per_item_recon_chunks: list[torch.Tensor] = []
    per_item_group_chunks: list[torch.Tensor] = []
    # View tensors cached on CPU so a downstream rank-based viz can run a
    # short forward pass on just the selected items without needing to
    # re-index the (potentially DDP-sharded) test dataset.
    va_lat_chunks: list[torch.Tensor] = []
    va_par_chunks: list[torch.Tensor] = []
    vb_lat_chunks: list[torch.Tensor] = []
    vb_par_chunks: list[torch.Tensor] = []

    for batch in dataloader:
        stroke_idx, va_latents, va_params, vb_latents, vb_params = batch
        stroke_idx = stroke_idx.to(device, non_blocking=True)
        va_latents = va_latents.to(device, non_blocking=True)
        va_params = va_params.to(device, non_blocking=True)
        vb_latents = vb_latents.to(device, non_blocking=True)
        vb_params = vb_params.to(device, non_blocking=True)

        z_a = _embed_view(stroke_embedder, image_embedder, example_learner,
                          va_latents, va_params,
                          return_prefix_embeddings=variable_prefix)
        z_b = _embed_view(stroke_embedder, image_embedder, example_learner,
                          vb_latents, vb_params,
                          return_prefix_embeddings=variable_prefix)

        # Unidirectional (a → b) reconstruction, matching train_epoch.
        # No subsampling in eval so loss_recon is a stable, dataset-wide
        # average over every item.
        pred_b, gt_b = _reconstruct_cross_view(
            stroke_embedder, renderer, z_a, vb_params, vb_latents,
        )
        loss_recon = F.mse_loss(pred_b, gt_b)

        B_loc, E_loc = vb_latents.shape[:2]
        pred_be = pred_b.view(B_loc, E_loc, *pred_b.shape[1:])
        gt_be   = gt_b.view(B_loc, E_loc, *gt_b.shape[1:])

        if return_per_item:
            # Per-anchor recon: mean over (E, C, H, W) → (B,).  Matches the
            # granularity of one dataloader item, so ranking / per-dataset
            # aggregation and group_id attribution line up one-to-one.
            per_item = ((pred_be - gt_be) ** 2).mean(dim=(1, 2, 3, 4))
            per_item_recon_chunks.append(per_item.detach())   # gathered on device
            per_item_group_chunks.append(stroke_idx.detach()) # gathered on device
            va_lat_chunks.append(va_latents.detach().cpu())
            va_par_chunks.append(va_params.detach().cpu())
            vb_lat_chunks.append(vb_latents.detach().cpu())
            vb_par_chunks.append(vb_params.detach().cpu())

        if variable_prefix:
            # Mean over B, C, H, W — keep E axis so we can report per-prefix.
            per_k = ((pred_be - gt_be) ** 2).mean(dim=(0, 2, 3, 4))  # (E,)
            if per_k_recon is None:
                per_k_recon = torch.zeros(E_loc, device=device)
            per_k_recon += per_k

        z_a_c = z_a[:, -1] if variable_prefix else z_a
        z_b_c = z_b[:, -1] if variable_prefix else z_b
        contrastive_mask = (
            stroke_is_contrastive[stroke_idx]
            if stroke_is_contrastive is not None else None
        )
        z_a_g, z_b_g, stroke_idx_g, mask_g = _all_gather_with_grad(
            z_a_c, z_b_c, stroke_idx, contrastive_mask,
        )
        loss_c, pos_sim, neg_sim = _contrastive_loss(
            z_a_g, z_b_g, stroke_idx_g, temperature, loss_type, mask_g,
            recon_as_negatives=recon_as_negatives,
        )

        loss = lambda_contrastive * loss_c + lambda_recon * loss_recon

        totals["loss"]             += loss.detach()
        totals["loss_contrastive"] += loss_c.detach()
        totals["loss_recon"]       += loss_recon.detach()
        totals["pos_sim"]          += pos_sim
        totals["neg_sim"]          += neg_sim

    n = len(dataloader)
    out = {k: (v / n).item() for k, v in totals.items()}
    if per_k_recon is not None:
        per_k_recon = per_k_recon / n
        for k in range(per_k_recon.shape[0]):
            out[f"loss_recon_k{k + 1}"] = per_k_recon[k].item()

    if return_per_item:
        def _cat(chunks: list[torch.Tensor]) -> torch.Tensor:
            return torch.cat(chunks, dim=0) if chunks else torch.empty(0, device=device)

        per_item_extras = {
            "per_item_recon":     _cat(per_item_recon_chunks),
            "per_item_group_id":  _cat(per_item_group_chunks),
            "va_latents":         _cat(va_lat_chunks),
            "va_params":          _cat(va_par_chunks),
            "vb_latents":         _cat(vb_lat_chunks),
            "vb_params":          _cat(vb_par_chunks),
        }
        return out, per_item_extras
    return out


# ---------------------------------------------------------------------------
# Similarity grid visualisation
# ---------------------------------------------------------------------------


def similarity_grid_figure(
    sim: np.ndarray,  # (R, C) cosine-similarity matrix
    labels: list[str],  # R row labels (view A stroke types)
    col_labels: list[str] | None = None,  # C col labels (defaults to ``labels``)
    col_split: int | None = None,  # draw vertical separator after this col
    title: str = "Cosine similarity",
    x_label: str = "view B",
    y_label: str = "view A",
) -> Figure:
    """Render a cosine-similarity matrix as a labelled heatmap.

    Supports both square (K × K) grids — rows = view A, cols = view B — and
    rectangular grids where rows and columns are drawn from different pools
    (e.g. unseen-vs-(unseen ∪ train)). Pass ``col_labels`` and optionally
    ``col_split`` to draw a vertical separator between two column groups.

    Args:
        sim:        (R, C) numpy array of cosine similarities in [-1, 1].
        labels:     Tick labels for rows (R entries).  Also used for columns
                    when ``col_labels`` is None (symmetric case).
        col_labels: Tick labels for columns (C entries).  Defaults to
                    ``labels`` for the symmetric K × K case.
        col_split:  Optional column index at which to draw a vertical dashed
                    separator (useful to visually distinguish two column
                    groups in a rectangular grid).
        title:      Figure title.
        x_label:    X-axis label (default "view B").
        y_label:    Y-axis label (default "view A").

    Returns:
        A matplotlib Figure.  The caller is responsible for closing it
        (``plt.close(fig)``) after use.
    """
    R = len(labels)
    if col_labels is None:
        col_labels = labels
    C = len(col_labels)

    # Keep cells roughly square by scaling the figure to the matrix shape.
    fig = Figure(figsize=(max(4, C * 0.9), max(4, R * 0.9)), dpi=300)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(sim, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="equal")
    ax.set_xticks(range(C))
    ax.set_yticks(range(R))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlabel(x_label, fontsize=18)
    ax.set_ylabel(y_label, fontsize=18)
    for i in range(R):
        for j in range(C):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")
    if col_split is not None and 0 < col_split < C:
        # Vertical dashed separator between column groups.
        ax.axvline(col_split - 0.5, color="lime", linestyle="--",linewidth=3.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def similarity_grid_plotly(
    sim: np.ndarray,  # (R, C) cosine-similarity matrix
    labels: list[str],  # R row labels (view A stroke types)
    col_labels: list[str] | None = None,  # C col labels (defaults to ``labels``)
    col_split: int | None = None,  # draw vertical separator after this col
    title: str = "Cosine similarity",
    x_label: str = "view B",
    y_label: str = "view A",
    max_ticklabels: int = 40,
):
    """Render a cosine-similarity matrix as an interactive Plotly heatmap.

    One pixel-per-cell heatmap with hover tooltips showing the exact row/col
    stroke names and similarity value. Scales gracefully to hundreds of
    stroke types — identification is handled by hover, so the visual stays
    compact regardless of K.

    Mirrors :func:`similarity_grid_figure`'s signature so the two are
    interchangeable at call sites (the matplotlib version is kept as a
    fallback for contexts where interactive Plotly panels aren't desired).

    Args:
        sim:            (R, C) numpy array of cosine similarities in [-1, 1].
        labels:         Row tick labels (R entries).  Also used for columns
                        when ``col_labels`` is None.
        col_labels:     Column tick labels (C entries).
        col_split:      Optional column index at which to draw a vertical
                        dashed separator (for rectangular cross-pool grids).
        title:          Figure title.
        x_label:        X-axis label.
        y_label:        Y-axis label.
        max_ticklabels: When R or C exceeds this threshold, axis tick labels
                        are suppressed and identification is delegated to
                        hover.  Keeps the rendering readable at large K.

    Returns:
        A ``plotly.graph_objects.Figure``.  Pass directly to
        ``wandb.log({"key": fig})`` — wandb auto-detects Plotly figures.
    """
    import plotly.graph_objects as go

    R = len(labels)
    if col_labels is None:
        col_labels = labels
    C = len(col_labels)

    # Plotly default has y=0 at the bottom; matplotlib imshow has y=0 at the
    # top.  Reverse the y axis so orientation matches the matplotlib version
    # (row 0 at top), keeping visual continuity for readers of this codebase.
    fig = go.Figure(
        data=go.Heatmap(
            z=sim,
            x=col_labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu",
            reversescale=True,  # high = red, low = blue (matches matplotlib RdBu_r)
            colorbar=dict(title="sim", thickness=12),
            hovertemplate=(
                f"{y_label}: %{{y}}<br>"
                f"{x_label}: %{{x}}<br>"
                "sim: %{z:.3f}<extra></extra>"
            ),
        )
    )

    # Keep cells square at any K.  The y-axis scale is anchored to x so
    # browser zoom preserves aspect ratio.
    show_ticks = max(R, C) <= max_ticklabels
    fig.update_xaxes(
        title=x_label,
        side="bottom",
        tickangle=-45,
        tickfont=dict(size=9),
        showticklabels=show_ticks,
        type="category",
        constrain="domain",
    )
    fig.update_yaxes(
        title=y_label,
        autorange="reversed",
        tickfont=dict(size=9),
        showticklabels=show_ticks,
        type="category",
        scaleanchor="x",
        scaleratio=1,
    )

    if col_split is not None and 0 < col_split < C:
        # Draw a vertical dashed separator between column groups.  On a
        # plotly categorical axis, the boundary between column index
        # ``col_split - 1`` and ``col_split`` sits at x = col_split - 0.5.
        fig.add_shape(
            type="line",
            xref="x", yref="paper",
            x0=col_split - 0.5, x1=col_split - 0.5,
            y0=0, y1=1,
            line=dict(color="black", width=1.2, dash="dash"),
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=12)),
        margin=dict(l=80, r=40, t=60, b=80),
        # Size scales mildly with K but is capped so the wandb panel stays
        # bounded; hover handles identification at large K.
        width=min(1100, max(420, 18 * C + 160)),
        height=min(1100, max(420, 18 * R + 160)),
    )
    return fig


@torch.no_grad()
def sample_eval_views(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    dataset,                # ContrastiveDataset
    device: torch.device,
    seed: int = 0,
    vis_batch_size: int = 0,
) -> dict[str, Any]:
    """Sample one (view_a, view_b) pair per stroke entry and embed both views.

    One row per stroke *entry* (pipeline spec).  For K>1 entries, a single
    representative variant is drawn via ``dataset.sample_by_entry_idx`` and
    all of view A, view B, and the vis pool are slices of that one variant;
    this reduces to the "one variant per row" case for K==1 entries so the
    sim / reconstruction grids behave identically to the pre-variant API.

    ``seed`` makes both the variant pick and the within-variant slice
    deterministic, so the same images reappear every epoch.  When
    ``vis_batch_size > 0`` an extra pool of visualisation targets (disjoint
    from view A/B) is drawn from the same variant.

    Returns a dict with keys:
        labels:      list[str]                 — one name per entry
        va_latents:  (K, E, C, H, W) tensor on ``device``
        va_params:   (K, E, P, 4)              on ``device``
        vb_latents:  (K, E, C, H, W)           on ``device``
        vb_params:   (K, E, P, 4)              on ``device``
        z_a:         (K, cond_dim)             — raw (un-normalised) embeddings
        z_b:         (K, cond_dim)
        vis_latents: (K, vis_batch_size, C, H, W) on ``device``  [iff vbs > 0]
        vis_params:  (K, vis_batch_size, P, 4)    on ``device``  [ditto]
    """
    for m in [stroke_embedder, image_embedder, example_learner]:
        m.eval()

    va_lat_list, va_par_list = [], []
    vb_lat_list, vb_par_list = [], []
    vis_lat_list, vis_par_list = [], []
    labels: list[str] = []

    for k, ds in enumerate(dataset.config.stroke_datasets):
        # if ds.config.name not in ["circle", "rectangle_corners", "line"]:
        #     continue
        va_lat, va_par, vb_lat, vb_par, vis_lat, vis_par = dataset.sample_by_entry_idx(
            k, seed=seed, vis_batch_size=vis_batch_size,
        )
        va_lat_list.append(va_lat.to(device))
        va_par_list.append(va_par.to(device))
        vb_lat_list.append(vb_lat.to(device))
        vb_par_list.append(vb_par.to(device))
        if vis_batch_size > 0:
            vis_lat_list.append(vis_lat.to(device))
            vis_par_list.append(vis_par.to(device))
        labels.append(ds.config.name)

    va_latents = torch.stack(va_lat_list, dim=0)  # (K, E, C, H, W)
    va_params  = torch.stack(va_par_list, dim=0)  # (K, E, P, 4)
    vb_latents = torch.stack(vb_lat_list, dim=0)
    vb_params  = torch.stack(vb_par_list, dim=0)

    z_a = _embed_view(stroke_embedder, image_embedder, example_learner,
                      va_latents, va_params)   # (K, D)
    z_b = _embed_view(stroke_embedder, image_embedder, example_learner,
                      vb_latents, vb_params)   # (K, D)

    out = {
        "labels":     labels,
        "va_latents": va_latents,
        "va_params":  va_params,
        "vb_latents": vb_latents,
        "vb_params":  vb_params,
        "z_a":        z_a,
        "z_b":        z_b,
    }
    if vis_batch_size > 0:
        out["vis_latents"] = torch.stack(vis_lat_list, dim=0)  # (K, V, C, H, W)
        out["vis_params"]  = torch.stack(vis_par_list, dim=0)  # (K, V, P, 4)
    return out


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


def cross_pool_similarity_matrix(
    primary_views: dict[str, Any],  # e.g. unseen eval_views
    secondary_views: dict[str, Any],  # e.g. train eval_views
) -> tuple[np.ndarray, list[str], list[str], int]:
    """Rectangular (K_primary) × (K_primary + K_secondary) similarity matrix.

    Columns are concatenated:
        [0 : K_primary)              — view B of the primary pool (intra-pool)
        [K_primary : K_primary+K_sec)— view A of the secondary pool (cross-pool)

    The left block is the usual square sim grid for the primary pool (its
    diagonal carries positive-pair similarity); the right block shows how
    each primary-pool type relates to every secondary-pool type.

    Returns:
        sim:        (K_primary, K_primary + K_secondary) numpy array.
        row_labels: K_primary row labels (primary stroke types).
        col_labels: K_primary + K_secondary col labels (primary first, then
                    secondary).
        col_split:  index at which primary columns end — pass to
                    ``similarity_grid_figure`` as ``col_split`` to draw the
                    visual separator.
    """
    za_p = F.normalize(primary_views["z_a"], dim=1)  # (K_p, D)
    zb_p = F.normalize(primary_views["z_b"], dim=1)  # (K_p, D)
    za_s = F.normalize(secondary_views["z_a"], dim=1)  # (K_s, D)

    left = za_p @ zb_p.T  # (K_p, K_p)
    right = za_p @ za_s.T  # (K_p, K_s)
    sim = torch.cat([left, right], dim=1).detach().cpu().numpy()

    row_labels = list(primary_views["labels"])
    col_labels = list(primary_views["labels"]) + list(secondary_views["labels"])
    col_split = len(row_labels)
    return sim, row_labels, col_labels, col_split


def cross_pool_neg_sim(
    primary_views: dict[str, Any],
    secondary_views: dict[str, Any],
) -> float:
    """Mean cosine similarity between primary view A and secondary view A.

    Since primary (e.g. unseen) and secondary (e.g. train) stroke types are
    disjoint by construction, every (primary, secondary) pair is a
    different-class pair — so the mean across all K_primary × K_secondary
    pairs is the cross-pool "negative" similarity, with no label filtering
    required.
    """
    za_p = F.normalize(primary_views["z_a"], dim=1)  # (K_p, D)
    za_s = F.normalize(secondary_views["z_a"], dim=1)  # (K_s, D)
    return (za_p @ za_s.T).mean().item()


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
    """Build a K×(2N) figure: rows = datasets, cols = [gt (N) | render (N)].

    Reads the visualisation pool from ``eval_views["vis_latents"]`` /
    ``eval_views["vis_params"]`` (shape ``(K, N, ...)``), which is disjoint
    from view A / view B so the reconstruction targets are not re-used as
    conditioning examples.  For each stroke type k we condition the renderer
    on ``z_a[k]`` and reconstruct all N visualisation examples.  Layout
    mirrors the per-dataset rank grids in the notebook: one row per dataset,
    left half is ground truth, right half is the render conditioned on the
    same variant's z_a.  Deterministic given the ``eval_views`` seed.
    """
    for m in [stroke_embedder, renderer]:
        m.eval()

    if "vis_latents" not in eval_views or "vis_params" not in eval_views:
        raise ValueError(
            "reconstruction_grid_figure requires eval_views to include "
            "'vis_latents' and 'vis_params'; call sample_eval_views with "
            "vis_batch_size > 0."
        )

    labels      = eval_views["labels"]
    z_a         = eval_views["z_a"]            # (K, D)
    vis_latents = eval_views["vis_latents"]    # (K, N, C, H, W)
    vis_params  = eval_views["vis_params"]     # (K, N, P, 4)

    K, N = vis_latents.shape[:2]

    target_lat = vis_latents.reshape(K * N, *vis_latents.shape[2:])  # (K*N, C, H, W)
    target_par = vis_params.reshape(K * N, *vis_params.shape[2:])    # (K*N, P, 4)
    cond_flat  = z_a.unsqueeze(1).expand(-1, N, -1).reshape(K * N, -1)   # (K*N, D)

    stroke_tokens = stroke_embedder(target_par)                # (K*N, T, D)
    pred_lat = renderer(stroke_tokens, cond=cond_flat)         # (K*N, C, H, W)

    gt_rgb   = vae_decode(vae, target_lat).detach().cpu().clamp(0, 1)    # (K*N, 3, H, W)
    pred_rgb = vae_decode(vae, pred_lat).detach().cpu().clamp(0, 1)
    gt_np   = gt_rgb.permute(0, 2, 3, 1).reshape(K, N, *gt_rgb.shape[2:], 3).numpy()
    pred_np = pred_rgb.permute(0, 2, 3, 1).reshape(K, N, *pred_rgb.shape[2:], 3).numpy()

    fig = Figure(figsize=(max(4, 2 * N * 1.6 + 2.2), max(2, K * 1.8) + 0.4))
    FigureCanvasAgg(fig)
    axes = fig.subplots(K, 2 * N, squeeze=False)

    for k in range(K):
        for n in range(N):
            ax_gt   = axes[k, n]
            ax_pred = axes[k, n + N]
            ax_gt.imshow(gt_np[k, n])
            ax_pred.imshow(pred_np[k, n])
            for ax in (ax_gt, ax_pred):
                ax.set_xticks([])
                ax.set_yticks([])
        axes[k, 0].set_ylabel(
            labels[k], fontsize=18, rotation=0, ha="right", va="center", labelpad=2,
        )

    for n in range(N):
        axes[0, n].set_title("gt" if n == 0 else "", fontsize=18)
        axes[0, n + N].set_title("render" if n == 0 else "", fontsize=18)

    fig.suptitle(title, fontsize=18)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Per-dataset / rank-based eval diagnostics
# ---------------------------------------------------------------------------


def _median(x: torch.Tensor) -> float:
    """Return median for a 1-D tensor.

    Empty input yields NaN — so downstream wandb tables don't silently
    drop rows for datasets that happened to receive zero items this epoch
    (e.g. a weight-zeroed entry in the ranged dataloader).
    """
    if x.numel() == 0:
        return float("nan")
    return float(x.float().cpu().median().item())


def per_dataset_recon_diagnostics(
    dataset: ContrastiveDataset,
    per_item_recon: torch.Tensor,     # (N,)
    per_item_group_id: torch.Tensor,  # (N,) int
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Split per-item recon losses by entry_idx; compute median.

    Returns:
        global_metrics: dict with ``loss_recon_median``.  Global
            ``loss_recon`` (mean) is already in ``evaluate()``'s scalar
            dict; the median here is the additional distributional
            summary.
        rows: one dict per entry_idx with keys
            ``dataset``, ``n_items``, ``loss_recon_median``.
            Suitable for direct insertion into a ``wandb.Table``.
    """
    global_metrics = {"loss_recon_median": _median(per_item_recon)}

    entry_idx = dataset.group_ids_to_entry_idx(per_item_group_id).cpu()
    recon_cpu = per_item_recon.detach().cpu()

    rows: list[dict[str, Any]] = []
    for i, ds in enumerate(dataset.config.stroke_datasets):
        mask = entry_idx == i
        sub = recon_cpu[mask]
        rows.append({
            "dataset": ds.config.name,
            "n_items": int(sub.numel()),
            "loss_recon_median": _median(sub),
        })
    return global_metrics, rows


@torch.no_grad()
def reconstruction_grid_by_rank_figure(
    stroke_embedder: nn.Module,
    image_embedder: nn.Module,
    example_learner: nn.Module,
    renderer: nn.Module,
    vae: Any,
    dataset: ContrastiveDataset,
    per_item: dict[str, torch.Tensor],
    device: torch.device,
    k_per_rank: int = 3,
    random_seed: int = 0,
    title: str = "Reconstruction by rank",
) -> Figure:
    """Best / random / worst reconstruction grid, per stroke dataset.

    ``per_item`` is the dict returned by ``evaluate(..., return_per_item=True)``
    (optionally after an ``accelerator.gather`` across ranks): keys
    ``per_item_recon``, ``per_item_group_id``, ``va_latents``, ``va_params``,
    ``vb_latents``, ``vb_params``.

    Let V = ``k_per_rank``, N = number of stroke datasets in ``dataset``.
    Produces a ``(2 + V) × (2 * N)`` grid:
        columns 2e / 2e+1 : GT / recon for dataset e
        row 0             : best  (lowest per-anchor recon loss in each dataset)
        rows 1 … V        : V random samples (re-seeded per epoch via random_seed)
        row V+1           : worst (highest per-anchor recon loss in each dataset)
    """
    for m in [stroke_embedder, image_embedder, example_learner, renderer]:
        m.eval()

    losses_cpu = per_item["per_item_recon"].detach().cpu()
    groups_cpu = per_item["per_item_group_id"].detach().cpu()
    n_items = losses_cpu.numel()

    if n_items == 0:
        fig = Figure(figsize=(4, 2))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(1, 1, 1)
        ax.text(0.5, 0.5, "(no eval items)", ha="center", va="center")
        ax.set_axis_off()
        return fig

    N_ds = len(dataset.config.stroke_datasets)
    V = k_per_rank  # number of random rows

    # Map every eval item to its stroke-dataset entry index.
    entry_idx_per_item = dataset.group_ids_to_entry_idx(groups_cpu)  # (n_items,)

    # Per-dataset: select indices of best, V random, and worst items.
    # Each list element is either a global item index (int) or None (no data).
    ds_best:  list[int | None] = []
    ds_rands: list[list[int | None]] = []
    ds_worst: list[int | None] = []

    for e in range(N_ds):
        bucket = (entry_idx_per_item == e).nonzero(as_tuple=False).squeeze(-1)
        if bucket.numel() == 0:
            ds_best.append(None)
            ds_rands.append([None] * V)
            ds_worst.append(None)
            continue

        b_losses = losses_cpu[bucket]
        order = torch.argsort(b_losses)
        ds_best.append(int(bucket[order[0]].item()))
        ds_worst.append(int(bucket[order[-1]].item()))

        # Random sample from the bucket (may repeat best/worst for tiny buckets).
        gen = torch.Generator().manual_seed(random_seed + e)
        n_bucket = bucket.numel()
        perm = torch.randperm(n_bucket, generator=gen)
        rands: list[int | None] = [
            int(bucket[perm[j]].item()) if j < n_bucket else None
            for j in range(V)
        ]
        ds_rands.append(rands)

    # Collect all non-None indices; deduplicate while preserving order so a
    # dataset with 1 item (best == worst) only renders once.
    render_order: list[int] = []
    seen: dict[int, int] = {}  # global_idx -> position in render_order
    for gi_lists in (
        [b for b in ds_best if b is not None],
        [r for rands in ds_rands for r in rands if r is not None],
        [w for w in ds_worst if w is not None],
    ):
        for gi in gi_lists:
            if gi not in seen:
                seen[gi] = len(render_order)
                render_order.append(gi)

    all_idx = torch.tensor(render_order, dtype=torch.long)
    M = len(all_idx)

    va_latents = per_item["va_latents"][all_idx].to(device)  # (M, E, C, H, W)
    va_params  = per_item["va_params"][all_idx].to(device)
    vb_latents = per_item["vb_latents"][all_idx].to(device)
    vb_params  = per_item["vb_params"][all_idx].to(device)

    z_a = _embed_view(stroke_embedder, image_embedder, example_learner,
                      va_latents, va_params)                   # (M, D)
    pred_b, gt_b = _reconstruct_cross_view(
        stroke_embedder, renderer, z_a, vb_params, vb_latents,
    )  # (M*E, C, H, W)

    E = vb_latents.shape[1]
    pred_be = pred_b.view(M, E, *pred_b.shape[1:])
    gt_be   = gt_b.view(M, E, *gt_b.shape[1:])

    # Show the first of E targets per item.
    gt_rgb   = vae_decode(vae, gt_be[:, 0]).detach().cpu().clamp(0, 1)
    pred_rgb = vae_decode(vae, pred_be[:, 0]).detach().cpu().clamp(0, 1)
    gt_np    = gt_rgb.permute(0, 2, 3, 1).numpy()
    pred_np  = pred_rgb.permute(0, 2, 3, 1).numpy()

    # --- Build figure: (2+V) rows × (2*N_ds) columns ---
    n_rows = 2 + V
    n_cols = 2 * N_ds
    row_labels = ["best"] + [f"rand {j + 1}" for j in range(V)] + ["worst"]

    fig = Figure(figsize=(max(4, n_cols * 1.8), 1.8 * n_rows + 0.8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(n_rows, n_cols, squeeze=False)

    def _draw_cell(row: int, e: int, gi: int, show_ds_name: bool = False) -> None:
        flat = seen[gi]
        ax_gt   = axes[row, 2 * e]
        ax_pred = axes[row, 2 * e + 1]
        ax_gt.imshow(gt_np[flat])
        ax_pred.imshow(pred_np[flat])
        loss_val = float(losses_cpu[gi].item())
        gid = int(groups_cpu[gi].item())
        try:
            glabel = dataset.group_label(gid)
        except Exception:
            glabel = f"gid={gid}"
        title_lines = (
            [dataset.config.stroke_datasets[e].config.name] if show_ds_name else []
        ) + [f"{glabel}", f"L={loss_val:.4f}"]
        ax_gt.set_title("\n".join(title_lines), fontsize=6)
        for ax in (ax_gt, ax_pred):
            ax.set_xticks([])
            ax.set_yticks([])

    def _blank_cell(row: int, e: int, show_ds_name: bool = False) -> None:
        for sub_col in (2 * e, 2 * e + 1):
            ax = axes[row, sub_col]
            if show_ds_name and sub_col == 2 * e:
                ax.set_title(
                    dataset.config.stroke_datasets[e].config.name, fontsize=6
                )
            ax.set_axis_off()

    for e in range(N_ds):
        # Row 0: best
        if ds_best[e] is not None:
            _draw_cell(0, e, ds_best[e], show_ds_name=True)
        else:
            _blank_cell(0, e, show_ds_name=True)

        # Rows 1…V: random
        for j, rg in enumerate(ds_rands[e]):
            if rg is not None:
                _draw_cell(1 + j, e, rg)
            else:
                _blank_cell(1 + j, e)

        # Row V+1: worst
        if ds_worst[e] is not None:
            _draw_cell(V + 1, e, ds_worst[e])
        else:
            _blank_cell(V + 1, e)

        # Label the GT/recon columns at the top of the first dataset only.
        if e == 0:
            axes[0, 0].set_ylabel(f"{row_labels[0]}\nGT", fontsize=8)
            axes[0, 1].set_ylabel(f"{row_labels[0]}\nrecon", fontsize=8)
            for row in range(1, n_rows):
                axes[row, 0].set_ylabel(f"{row_labels[row]}\nGT", fontsize=8)
                axes[row, 1].set_ylabel("recon", fontsize=7)

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
