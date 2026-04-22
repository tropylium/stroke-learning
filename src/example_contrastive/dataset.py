"""
Dataset for the contrastive example-learning pre-training task.

Each data point consists of two independent *views* of the same stroke type:
  - view_a: num_examples (latent, params) pairs sampled from stroke dataset k
  - view_b: another num_examples pairs from the same dataset k, non-overlapping
             with view_a

The stroke type index is returned as a label so that the NT-Xent loss can treat
items with the same index as positives and all others as negatives.

Augments are applied identically to both views — the only source of variation
between them is which underlying stroke instances are sampled.
"""

import logging

import torch
from pydantic import BaseModel, model_validator
from torch.utils.data import Dataset

import src.strokes_v2.augments  # noqa: F401 — registers all augments (Pad, Permute, …)
from src.strokes_v2.augment import build_augment
from src.strokes_v2.stroke_dataset import StrokeDataset
from src.strokes_v2.variant_dataset import VariantDataset

AnyDataset = StrokeDataset | VariantDataset


class ContrastiveDatasetConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    stroke_datasets: list[AnyDataset]
    num_examples: int
    max_num_params: int
    length: int
    seed: int

    # Augmentation pipeline applied to stroke param tensors in order.
    # Each entry is a plain dict matching a registered AugmentConfig
    # (e.g. {"type": "pad", "max_length": 4} or {"type": "permute", "length": 4}).
    augments: list[dict] = []

    # Per-dataset index ranges: stroke_ranges[i] = (start, end) restricts
    # which indices dataset i may sample from.
    #   StrokeDataset  — restricts flat example indices [start, end)
    #   VariantDataset — restricts variant indices [start, end)
    # Use this to wall off train and test pools. None means use the full dataset.
    stroke_ranges: list[tuple[int, int]] | None = None

    # Normalised sampling weights, one per dataset. Must sum to 1.
    # If None, all datasets are sampled uniformly.
    stroke_weights: list[float] | None = None

    # When True, allow constructing the dataset with a single entry.
    # Training requires >= 2 entries (NT-Xent / SupCon needs within-batch
    # negatives), but eval-only uses — e.g. an unseen-stroke evaluation
    # dataset used purely for cross-pool metrics against a separate training
    # pool — can tolerate a single entry since the within-batch negatives are
    # not used in isolation.  Defaults to False to keep training safe.
    allow_single_type: bool = False

    @model_validator(mode="after")
    def _validate(self):
        if self.num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {self.num_examples}")
        min_types = 1 if self.allow_single_type else 2
        if len(self.stroke_datasets) < min_types:
            raise ValueError(
                f"ContrastiveDataset requires at least {min_types} dataset(s); "
                f"got {len(self.stroke_datasets)}. "
                "For training, >= 2 are needed so NT-Xent/SupCon has "
                "meaningful within-batch negatives; pass allow_single_type=True "
                "for eval-only datasets that don't use within-batch negatives "
                "in isolation."
            )
        if self.stroke_ranges is not None:
            if len(self.stroke_ranges) != len(self.stroke_datasets):
                raise ValueError(
                    f"stroke_ranges length ({len(self.stroke_ranges)}) must match "
                    f"stroke_datasets length ({len(self.stroke_datasets)})."
                )
            for i, (start, end) in enumerate(self.stroke_ranges):
                if start < 0 or end <= start:
                    raise ValueError(
                        f"stroke_ranges[{i}] = ({start}, {end}) is invalid; "
                        f"require 0 <= start < end."
                    )
        if self.stroke_weights is not None:
            if len(self.stroke_weights) != len(self.stroke_datasets):
                raise ValueError(
                    f"stroke_weights length ({len(self.stroke_weights)}) must match "
                    f"stroke_datasets length ({len(self.stroke_datasets)})."
                )
            if any(w < 0 for w in self.stroke_weights):
                raise ValueError("stroke_weights must all be non-negative.")
        return self


class ContrastiveDataset(Dataset):
    """Contrastive pre-training dataset backed by VAE latents.

    Wraps two or more v2 StrokeDatasets (all loaded with latents). Each data
    point randomly picks one stroke dataset, then samples 2 * num_examples
    *distinct* indices from it, splitting them into two non-overlapping views.
    Stroke param tensors are passed through the configured augment pipeline
    so that all items in a DataLoader batch collate cleanly.

    The contrastive label (stroke_idx) identifies which stroke type was chosen.
    Within a batch, two items with the same stroke_idx form a positive pair;
    all other pairs are negatives for the NT-Xent loss.

    Returns:
        stroke_idx:       int — index into config.stroke_datasets
        view_a_latents:   (num_examples, C, H, W)  — VAE latents, view A
        view_a_params:    (num_examples, max_num_params, 4)  after augments
        view_b_latents:   (num_examples, C, H, W)  — VAE latents, view B
        view_b_params:    (num_examples, max_num_params, 4)  after augments

    RNG is seeded per (index, epoch) for full reproducibility.
    Per-item augments are rebuilt at the start of each epoch (via update_epoch)
    so that random augments draw fresh decisions every epoch, preventing the
    model from memorising a fixed augmentation pattern.
    """

    def __init__(
        self,
        config: ContrastiveDatasetConfig,
        logger: logging.Logger,
        epoch: int = 0,
        seed_hash: int | None = None,
    ):
        self.config = config
        self.epoch = epoch
        self.effective_seed = (
            config.seed
            if seed_hash is None
            else (config.seed + seed_hash * 2026) & 0xFFFFFFFF
        )

        for i, ds in enumerate(config.stroke_datasets):
            if not ds.has_latents:
                name = _ds_name(ds)
                raise ValueError(
                    f"stroke_datasets[{i}] ({name}) "
                    f"has no latents loaded. Load with mode='latents' or mode='all'."
                )

        for i, ds in enumerate(config.stroke_datasets):
            if isinstance(ds, StrokeDataset):
                actual = ds.num_params
                if actual > config.max_num_params:
                    raise ValueError(
                        f"stroke_datasets[{i}] ({_ds_name(ds)}) "
                        f"has num_params={actual} which exceeds "
                        f"max_num_params={config.max_num_params}."
                    )

        # Verify each dataset has a large enough pool for 2 * num_examples samples.
        # StrokeDataset: pool = example count (or range size).
        # VariantDataset: pool = examples_per_variant (drawn from one variant at a time).
        needed = 2 * config.num_examples
        for i, ds in enumerate(config.stroke_datasets):
            if isinstance(ds, VariantDataset):
                pool = ds.config.examples_per_variant
            elif config.stroke_ranges is not None:
                pool = config.stroke_ranges[i][1] - config.stroke_ranges[i][0]
            else:
                pool = len(ds)
            if pool < needed:
                raise ValueError(
                    f"stroke_datasets[{i}] ({_ds_name(ds)}) "
                    f"has pool size {pool} which is less than 2 * num_examples = {needed}. "
                    f"Reduce num_examples or increase the dataset / pool size."
                )

        # For VariantDataset entries, each variant is its own positive group,
        # so labels must be unique per variant. Precompute per-entry offsets so
        # group_id = _label_offset[i] + variant_idx (for VariantDataset entries)
        # or group_id = i                           (for StrokeDataset entries).
        # StrokeDataset entries occupy indices [0, N_stroke); VariantDataset
        # entries are stacked after.
        n_stroke = sum(1 for ds in config.stroke_datasets if isinstance(ds, StrokeDataset))
        self._label_offsets: list[int] = []
        offset = n_stroke
        for ds in config.stroke_datasets:
            self._label_offsets.append(offset if isinstance(ds, VariantDataset) else 0)
            if isinstance(ds, VariantDataset):
                offset += ds.config.num_variants

        # Pre-build weight tensor for stroke type sampling.
        if config.stroke_weights is not None:
            self._stroke_weights = torch.tensor(config.stroke_weights, dtype=torch.float32)
        else:
            self._stroke_weights = torch.ones(len(config.stroke_datasets), dtype=torch.float32)

        self._augments = self._build_augments(epoch)

        aug_names = [a["type"] for a in config.augments]
        weights_str = (
            f"[{', '.join(f'{w:.2f}' for w in self._stroke_weights.tolist())}]"
            if config.stroke_weights is not None else "uniform"
        )
        logger.info(
            f"ContrastiveDataset ready: {config.length} data points, "
            f"{config.num_examples} examples per view (2 views), "
            f"{len(config.stroke_datasets)} stroke type(s), "
            f"weights={weights_str}, "
            f"max_num_params={config.max_num_params}, "
            f"augments={aug_names}"
        )

    def _build_augments(self, epoch: int) -> list[list]:
        """Build one augment instance per (item, augment-slot) for the given epoch.

        Both views share the same augment instances for a given item index so
        that any random decisions (e.g. which slot to permute) are consistent
        across views. This means the *type* of augmentation is the same for
        both views, while the stroke *instances* still differ.
        """
        return [
            [
                build_augment(
                    aug_cfg,
                    rng=torch.Generator(device="cpu").manual_seed(
                        (
                            self.effective_seed
                            + (aug_idx + 1) * 1_000_003
                            + i
                            + epoch * self.config.length
                        )
                        & 0xFFFFFFFF
                    ),
                )
                for aug_idx, aug_cfg in enumerate(self.config.augments)
            ]
            for i in range(self.config.length)
        ]

    def update_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def sample_by_stroke_idx(
        self,
        stroke_idx: int,
        seed: int | None = None,
        vis_batch_size: int = 0,
    ) -> tuple[
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
        """Sample one (view_a, view_b, vis) triple from a specific stroke type.

        The first two pools (view A/B, each of size ``num_examples``) are what
        the example learner consumes to build its conditioning embedding.  The
        optional third pool (``vis_batch_size`` strokes, defaulting to empty)
        is intended purely for visualisation — e.g. a reconstruction grid that
        should be decoupled from ``num_examples`` — and is drawn without
        replacement alongside view A/B so no stroke instance is shared across
        the three pools.  The same per-item augment pipeline is applied to all
        three.

        Args:
            stroke_idx:     Index into ``config.stroke_datasets``.
            seed:           Optional RNG seed; defaults to ``config.seed + stroke_idx``.
            vis_batch_size: Number of additional strokes to sample for the
                            visualisation pool.  Set to 0 to skip.

        Returns:
            view_a_latents: (num_examples, C, H, W)
            view_a_params:  (num_examples, max_num_params, 4)
            view_b_latents: (num_examples, C, H, W)
            view_b_params:  (num_examples, max_num_params, 4)
            vis_latents:    (vis_batch_size, C, H, W)
            vis_params:     (vis_batch_size, max_num_params, 4)
        """
        if seed is None:
            seed = (self.effective_seed + stroke_idx) & 0xFFFFFFFF
        rng = torch.Generator(device="cpu").manual_seed(seed)

        ds = self.config.stroke_datasets[stroke_idx]
        ne = self.config.num_examples
        n  = 2 * ne + vis_batch_size

        if isinstance(ds, VariantDataset):
            if self.config.stroke_ranges is not None:
                start, end = self.config.stroke_ranges[stroke_idx]
                variant_idx = int(torch.randint(start, end, (1,), generator=rng).item())
            else:
                variant_idx = int(torch.randint(0, ds.config.num_variants, (1,), generator=rng).item())
            pool_params, pool_latents = ds[variant_idx]
            pool_size = pool_params.shape[0]
            if pool_size < n:
                raise ValueError(
                    f"sample_by_stroke_idx: stroke_datasets[{stroke_idx}] "
                    f"({_ds_name(ds)}) examples_per_variant={pool_size} "
                    f"< 2 * num_examples + vis_batch_size = {n}."
                )
            perm = torch.randperm(pool_size, generator=rng)[:n]
            view_a_latents = pool_latents[perm[:ne]]
            view_b_latents = pool_latents[perm[ne:2 * ne]]
            view_a_params  = pool_params[perm[:ne]]
            view_b_params  = pool_params[perm[ne:2 * ne]]
            vis_latents    = pool_latents[perm[2 * ne:]]
            vis_params     = pool_params[perm[2 * ne:]]
        else:
            if self.config.stroke_ranges is not None:
                start, end = self.config.stroke_ranges[stroke_idx]
                pool_size = end - start
                if pool_size < n:
                    raise ValueError(
                        f"sample_by_stroke_idx: stroke_datasets[{stroke_idx}] "
                        f"({_ds_name(ds)}) pool size {pool_size} "
                        f"< 2 * num_examples + vis_batch_size = {n}."
                    )
                perm = torch.randperm(pool_size, generator=rng)[:n] + start
            else:
                if len(ds) < n:
                    raise ValueError(
                        f"sample_by_stroke_idx: stroke_datasets[{stroke_idx}] "
                        f"({_ds_name(ds)}) size {len(ds)} "
                        f"< 2 * num_examples + vis_batch_size = {n}."
                    )
                perm = torch.randperm(len(ds), generator=rng)[:n]
            view_a_latents = ds.latent_tensors[perm[:ne]]
            view_b_latents = ds.latent_tensors[perm[ne:2 * ne]]
            view_a_params  = ds.stroke_param_tensors[perm[:ne]]
            view_b_params  = ds.stroke_param_tensors[perm[ne:2 * ne]]
            vis_latents    = ds.latent_tensors[perm[2 * ne:]]
            vis_params     = ds.stroke_param_tensors[perm[2 * ne:]]

        # Apply the same augments used by __getitem__ for item index 0.
        for aug in self._augments[0]:
            view_a_params = aug.tensor_forward(view_a_params)
            view_b_params = aug.tensor_forward(view_b_params)
            if vis_batch_size > 0:
                vis_params = aug.tensor_forward(vis_params)

        return (
            view_a_latents, view_a_params,
            view_b_latents, view_b_params,
            vis_latents,    vis_params,
        )

    def __len__(self) -> int:
        return self.config.length

    def __getitem__(self, index: int):
        """
        Returns:
            stroke_idx:     int
            view_a_latents: (num_examples, C, H, W)
            view_a_params:  (num_examples, max_num_params, 4)
            view_b_latents: (num_examples, C, H, W)
            view_b_params:  (num_examples, max_num_params, 4)
        """
        rng = torch.Generator(device="cpu").manual_seed(
            self.effective_seed + index + self.epoch * self.config.length
        )

        # Pick a dataset entry for this sample (weighted or uniform).
        entry_idx = int(
            torch.multinomial(self._stroke_weights, 1, generator=rng).item()
        )
        ds = self.config.stroke_datasets[entry_idx]

        ne = self.config.num_examples
        n = 2 * ne

        if isinstance(ds, VariantDataset):
            # Sample a variant, then draw both views from its pool.
            if self.config.stroke_ranges is not None:
                start, end = self.config.stroke_ranges[entry_idx]
                variant_idx = int(torch.randint(start, end, (1,), generator=rng).item())
            else:
                variant_idx = int(torch.randint(0, ds.config.num_variants, (1,), generator=rng).item())

            pool_params, pool_latents = ds[variant_idx]  # (E, P, 4), (E, C, H, W)
            perm = torch.randperm(pool_params.shape[0], generator=rng)[:n]
            group_id = self._label_offsets[entry_idx] + variant_idx
        else:
            # StrokeDataset: sample flat example indices.
            if self.config.stroke_ranges is not None:
                start, end = self.config.stroke_ranges[entry_idx]
                pool_size = end - start
                perm = torch.randperm(pool_size, generator=rng)[:n] + start
            else:
                perm = torch.randperm(len(ds), generator=rng)[:n]
            group_id = entry_idx

        view_a_idx = perm[:ne]
        view_b_idx = perm[ne:]

        if isinstance(ds, VariantDataset):
            view_a_latents = pool_latents[view_a_idx]
            view_b_latents = pool_latents[view_b_idx]
            view_a_params  = pool_params[view_a_idx]
            view_b_params  = pool_params[view_b_idx]
        else:
            view_a_latents = ds.latent_tensors[view_a_idx]
            view_b_latents = ds.latent_tensors[view_b_idx]
            view_a_params  = ds.stroke_param_tensors[view_a_idx]
            view_b_params  = ds.stroke_param_tensors[view_b_idx]

        # Apply augment pipeline — both views share the same augment instances
        # so that random decisions (e.g. permutation order) are consistent.
        for aug in self._augments[index]:
            view_a_params = aug.tensor_forward(view_a_params)
            view_b_params = aug.tensor_forward(view_b_params)

        return (
            group_id,
            view_a_latents,
            view_a_params,
            view_b_latents,
            view_b_params,
        )


def _ds_name(ds: "AnyDataset") -> str:
    if isinstance(ds, VariantDataset):
        return f"pipeline_spec='{ds.config.pipeline_spec}'"
    return f"stroke_name='{ds.config.stroke_name}'"
