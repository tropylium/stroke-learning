"""
Dataset for the contrastive example-learning pre-training task.

Each data point is two independent *views* of the same *variant*:
  - view_a: ``num_examples`` (latent, params) pairs from variant v of dataset k
  - view_b: another ``num_examples`` pairs from the same variant, non-overlapping

The contrastive group id uniquely identifies a (dataset, variant) pair so that
NT-Xent / SupCon treats same-variant items as positives.

Range semantics (``stroke_ranges``) depend on the underlying dataset:
  - ``num_variants > 1``: range restricts which variant indices can be drawn;
    all ``examples_per_variant`` within a drawn variant remain in-pool.
  - ``num_variants == 1``: range restricts which example indices within the
    single variant can be drawn.  Needed because 1-variant pipelines (e.g. a
    plain stroke with no ``fixed(...)`` stage) have no variant axis to split.
"""

import logging

import torch
from pydantic import BaseModel, model_validator
from torch.utils.data import Dataset

import src.strokes_v2.augments  # noqa: F401 — registers all augments (Pad, Permute, …)
from src.strokes_v2.augment import build_augment
from src.strokes_v2.stroke_dataset import StrokeDataset


class ContrastiveDatasetConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    stroke_datasets: list[StrokeDataset]
    num_examples: int
    max_num_params: int
    length: int
    seed: int

    # Augmentation pipeline applied to stroke param tensors in order.
    augments: list[dict] = []

    # Per-dataset index range ``(start, end)``.  Axis depends on ``num_variants``
    # (see module docstring); ``None`` means the whole dataset is in-scope.
    stroke_ranges: list[tuple[int, int]] | None = None

    # Normalised sampling weights, one per dataset.  ``None`` == uniform.
    stroke_weights: list[float] | None = None

    # Allow eval-only construction with a single dataset entry.  Training
    # requires >= 2 contrastive groups total (sum of num_variants) for
    # within-batch negatives; this flag skips that check.
    allow_single_type: bool = False

    @model_validator(mode="after")
    def _validate(self):
        if self.num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {self.num_examples}")
        if not self.stroke_datasets:
            raise ValueError("stroke_datasets must be non-empty.")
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


def _entry_is_variant_axis(ds: StrokeDataset) -> bool:
    """True iff dataset ``ds`` uses variant-axis splitting (K > 1)."""
    return ds.config.num_variants > 1


class ContrastiveDataset(Dataset):
    """Contrastive pre-training dataset backed by VAE latents.

    Each item:
      1. picks a dataset (weighted or uniform),
      2. picks a variant from that dataset (or variant 0 for K==1 datasets),
      3. draws ``2 * num_examples`` distinct examples from the variant's pool,
      4. splits them into view A and view B.

    The returned ``group_id`` is a globally-unique label per (dataset, variant),
    so SupCon/NT-Xent can treat same-variant items across the batch as
    positives.  Ids are packed contiguously: dataset 0's variants occupy
    ``[0, K0)``, dataset 1's occupy ``[K0, K0+K1)``, etc.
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

        # Per-entry sanity checks.
        needed = 2 * config.num_examples
        for i, ds in enumerate(config.stroke_datasets):
            if not ds.has_latents:
                raise ValueError(
                    f"stroke_datasets[{i}] ({_ds_name(ds)}) has no latents loaded. "
                    f"Load with mode='latents' or mode='all'."
                )
            if ds.num_params > config.max_num_params:
                raise ValueError(
                    f"stroke_datasets[{i}] ({_ds_name(ds)}) has num_params="
                    f"{ds.num_params} which exceeds max_num_params={config.max_num_params}."
                )
            pool = self._entry_pool_size(i)
            if pool < needed:
                axis = "variants" if _entry_is_variant_axis(ds) else "examples"
                raise ValueError(
                    f"stroke_datasets[{i}] ({_ds_name(ds)}) has in-scope pool size "
                    f"{pool} ({axis}-axis) which is less than 2 * num_examples = {needed}. "
                    f"Reduce num_examples or grow the dataset / range."
                )

        # Global contrastive-group id offsets.  Each (dataset, variant) gets
        # its own unique id.  For K==1 pipelines the whole dataset collapses
        # to one id, matching the old "stroke type == one group" semantics.
        self._label_offsets: list[int] = []
        offset = 0
        for ds in config.stroke_datasets:
            self._label_offsets.append(offset)
            offset += ds.config.num_variants
        self._num_groups = offset

        min_groups = 1 if config.allow_single_type else 2
        if self._num_groups < min_groups:
            raise ValueError(
                f"ContrastiveDataset requires at least {min_groups} contrastive "
                f"group(s) (sum of num_variants across datasets); got "
                f"{self._num_groups}.  For training, >= 2 is needed so "
                f"NT-Xent/SupCon has meaningful within-batch negatives; pass "
                f"allow_single_type=True for eval-only datasets."
            )

        if config.stroke_weights is not None:
            self._stroke_weights = torch.tensor(config.stroke_weights, dtype=torch.float32)
        else:
            self._stroke_weights = torch.ones(
                len(config.stroke_datasets), dtype=torch.float32,
            )

        self._augments = self._build_augments(epoch)

        aug_names = [a["type"] for a in config.augments]
        weights_str = (
            f"[{', '.join(f'{w:.2f}' for w in self._stroke_weights.tolist())}]"
            if config.stroke_weights is not None else "uniform"
        )
        logger.info(
            f"ContrastiveDataset ready: {config.length} data points, "
            f"{config.num_examples} examples per view (2 views), "
            f"{len(config.stroke_datasets)} dataset(s), "
            f"{self._num_groups} contrastive group(s), "
            f"weights={weights_str}, "
            f"max_num_params={config.max_num_params}, "
            f"augments={aug_names}"
        )

    # ------------------------------------------------------------------ #
    # Helpers                                                             #
    # ------------------------------------------------------------------ #

    def group_ids_to_entry_idx(self, group_ids: torch.Tensor) -> torch.Tensor:
        """Vectorised group_id → entry_idx lookup.

        ``group_ids`` is an int tensor of any shape; the returned tensor has
        the same shape with ``entry_idx`` values.  Uses ``searchsorted`` on
        the packed offsets — O(N log D) where D = #datasets.
        """
        offsets = torch.tensor(
            self._label_offsets, dtype=torch.long, device=group_ids.device,
        )
        return torch.clamp_min(
            torch.searchsorted(offsets, group_ids.long(), right=True) - 1, 0,
        )

    def decode_group_id(self, group_id: int) -> tuple[int, int]:
        """Map a packed contrastive group id to ``(entry_idx, variant_idx)``.

        Inverse of the ``_label_offsets[entry_idx] + variant_idx`` encoding
        used by ``__getitem__``.
        """
        if group_id < 0 or group_id >= self._num_groups:
            raise ValueError(
                f"group_id {group_id} out of range [0, {self._num_groups})"
            )
        # Linear scan over _label_offsets; O(#datasets) is fine since the
        # dataset list is tiny (typically <= 20).
        for entry_idx in range(len(self._label_offsets) - 1, -1, -1):
            off = self._label_offsets[entry_idx]
            if group_id >= off:
                return entry_idx, group_id - off
        # Unreachable (guarded above), but keeps type-checkers happy.
        raise RuntimeError("unreachable")

    def group_label(self, group_id: int) -> str:
        """Human-readable label for a contrastive group.

        Returns the variant's fully-resolved pipeline-spec label (see
        ``StrokeDataset.variant_label``).  For single-variant entries this
        equals the dataset ``name``; for multi-variant entries it includes
        the concrete ``fixed(...)`` values (e.g.
        ``"circle+fixed(radius=0.42)"``).
        """
        entry_idx, variant_idx = self.decode_group_id(group_id)
        return self.config.stroke_datasets[entry_idx].variant_label(variant_idx)

    def _entry_pool_size(self, entry_idx: int) -> int:
        """In-scope pool size for the sanity check on entry ``entry_idx``.

        For K>1 this is "#variants in range" (each variant then yields E
        examples, of which 2*num_examples are drawn).  For K==1 this is
        "#examples in range" within the single variant.
        """
        ds = self.config.stroke_datasets[entry_idx]
        K = ds.config.num_variants
        E = ds.config.examples_per_variant
        rng = self.config.stroke_ranges
        if K > 1:
            return E  # every sampled variant has the full E examples available
        if rng is not None:
            return rng[entry_idx][1] - rng[entry_idx][0]
        return E

    def _build_augments(self, epoch: int) -> list[list]:
        """Build one augment instance per (item, augment-slot) for the given epoch.

        Both views share the same augment instances for a given item index so
        that any random decisions (e.g. which slot to permute) are consistent
        across views.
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

    def _draw_variant_and_pool(
        self,
        entry_idx: int,
        rng: torch.Generator,
        n_draw: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """Pick a variant from entry ``entry_idx`` and a permutation of its pool.

        Returns ``(pool_params, pool_latents, variant_idx, perm)`` where
        ``perm`` is a ``(n_draw,)`` index tensor into the variant's example
        pool.  Handles the K>1 (variant-axis range) and K==1 (example-axis
        range) cases uniformly.
        """
        ds = self.config.stroke_datasets[entry_idx]
        K = ds.config.num_variants
        rng_cfg = self.config.stroke_ranges

        if K > 1:
            if rng_cfg is not None:
                start, end = rng_cfg[entry_idx]
            else:
                start, end = 0, K
            variant_idx = int(
                torch.randint(start, end, (1,), generator=rng).item()
            )
            pool_params, pool_latents = ds[variant_idx]   # (E, P, 4), (E, C, H, W)
            perm = torch.randperm(pool_params.shape[0], generator=rng)[:n_draw]
        else:
            variant_idx = 0
            pool_params, pool_latents = ds[0]
            E = pool_params.shape[0]
            if rng_cfg is not None:
                start, end = rng_cfg[entry_idx]
            else:
                start, end = 0, E
            perm = torch.randperm(end - start, generator=rng)[:n_draw] + start

        return pool_params, pool_latents, variant_idx, perm

    def sample_by_entry_idx(
        self,
        entry_idx: int,
        seed: int | None = None,
        vis_batch_size: int = 0,
    ) -> tuple[
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
        """Sample one (view_a, view_b, vis) triple from dataset ``entry_idx``.

        For K>1 datasets, a single variant is drawn and all three pools share
        it — so the evaluation view is a "slice" of that one variant.  For
        K==1 datasets, the range is applied on the example axis.

        Returns:
            view_a_latents: (num_examples, C, H, W)
            view_a_params:  (num_examples, max_num_params, 4)
            view_b_latents: (num_examples, C, H, W)
            view_b_params:  (num_examples, max_num_params, 4)
            vis_latents:    (vis_batch_size, C, H, W)
            vis_params:     (vis_batch_size, max_num_params, 4)
        """
        if seed is None:
            seed = (self.effective_seed + entry_idx) & 0xFFFFFFFF
        rng = torch.Generator(device="cpu").manual_seed(seed)

        ne = self.config.num_examples
        n = 2 * ne + vis_batch_size

        pool_params, pool_latents, _, perm = self._draw_variant_and_pool(
            entry_idx, rng, n_draw=n,
        )
        if perm.shape[0] < n:
            ds = self.config.stroke_datasets[entry_idx]
            raise ValueError(
                f"sample_by_entry_idx: stroke_datasets[{entry_idx}] "
                f"({_ds_name(ds)}) in-scope pool size {perm.shape[0]} "
                f"< 2 * num_examples + vis_batch_size = {n}."
            )

        view_a_latents = pool_latents[perm[:ne]]
        view_b_latents = pool_latents[perm[ne:2 * ne]]
        view_a_params  = pool_params[perm[:ne]]
        view_b_params  = pool_params[perm[ne:2 * ne]]
        vis_latents    = pool_latents[perm[2 * ne:]]
        vis_params     = pool_params[perm[2 * ne:]]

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
            group_id:       int
            view_a_latents: (num_examples, C, H, W)
            view_a_params:  (num_examples, max_num_params, 4)
            view_b_latents: (num_examples, C, H, W)
            view_b_params:  (num_examples, max_num_params, 4)
        """
        rng = torch.Generator(device="cpu").manual_seed(
            self.effective_seed + index + self.epoch * self.config.length
        )

        entry_idx = int(
            torch.multinomial(self._stroke_weights, 1, generator=rng).item()
        )

        ne = self.config.num_examples
        pool_params, pool_latents, variant_idx, perm = self._draw_variant_and_pool(
            entry_idx, rng, n_draw=2 * ne,
        )
        group_id = self._label_offsets[entry_idx] + variant_idx

        view_a_idx = perm[:ne]
        view_b_idx = perm[ne:]

        view_a_latents = pool_latents[view_a_idx]
        view_b_latents = pool_latents[view_b_idx]
        view_a_params  = pool_params[view_a_idx]
        view_b_params  = pool_params[view_b_idx]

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


def _ds_name(ds: StrokeDataset) -> str:
    return f"name='{ds.config.name}'"
