"""
Dataset for the v2 example-based learning task.

Each data point consists of:
  - num_examples (latent, params) pairs drawn from a single stroke dataset
  - num_query query latents
  - the query stroke params as the prediction targets

Stroke param tensors are transformed by the configured augment pipeline before
being returned.  A typical pipeline is [Pad, Permute] — Pad first brings all
params to max_num_params length, then Permute reorders the slots.
The dataset always operates on pre-computed VAE latents (requires latents.npz).
"""

import logging

import torch
from pydantic import BaseModel, model_validator
from torch.utils.data import Dataset

import src.strokes_v2.augments  # noqa: F401 — registers all augments (Pad, Permute, …)
from src.strokes_v2.augment import build_augment
from src.strokes_v2.stroke_dataset import StrokeDataset


class ExampleLearningV2DatasetConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    stroke_datasets: list[StrokeDataset]
    num_examples: int
    num_query: int
    max_num_params: int
    length: int
    seed: int

    # Augmentation pipeline applied to stroke param tensors in order.
    # Each entry is a plain dict matching a registered AugmentConfig
    # (e.g. {"type": "pad", "max_length": 4} or {"type": "permute", "length": 4}).
    # Augments that require per-item randomness (e.g. Permute with length set)
    # are automatically built once per dataset item using a deterministic seed.
    augments: list[dict] = []

    # Per-dataset stroke index ranges: stroke_ranges[i] = (start, end) restricts
    # which underlying stroke indices dataset i may sample from.  Use this to
    # wall off train and test stroke pools so the renderer cannot memorise test
    # strokes by seeing them during training.  None means use the full dataset.
    stroke_ranges: list[tuple[int, int]] | None = None

    # Normalised sampling weights, one per stroke dataset. When None, each
    # dataset is sampled uniformly.  Must sum to 1 (enforce via config validator).
    stroke_weights: list[float] | None = None

    @model_validator(mode="after")
    def _validate(self):
        if self.num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {self.num_examples}")
        if self.num_query < 1:
            raise ValueError(f"num_query must be >= 1, got {self.num_query}")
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


class ExampleLearningV2Dataset(Dataset):
    """Few-shot example learning dataset backed by VAE latents.

    Wraps one or more v2 StrokeDatasets (all loaded with latents).  Each data
    point randomly picks one stroke dataset, then samples num_examples + num_query
    indices from it.  Stroke param tensors are then passed through the configured
    augment pipeline so that all items in a DataLoader batch collate cleanly.

    Returns:
        stroke_idx:      int — index into config.stroke_datasets
        example_latents: (num_examples, C, H, W)  — VAE latents for example images
        example_params:  (num_examples, max_num_params, 4)  after augments
        query_latents:   (num_query, C, H, W)     — VAE latents for query images
        query_params:    (num_query, max_num_params, 4)  after augments

    RNG is seeded per (index, epoch) for full reproducibility.
    Per-item augments are rebuilt at the start of each epoch (via update_epoch)
    so that random augments (e.g. Permute, MaskSpecial) draw fresh decisions
    every epoch, preventing the model from memorising a fixed augmentation
    pattern tied to specific stroke indices.
    """

    def __init__(
        self,
        config: ExampleLearningV2DatasetConfig,
        logger: logging.Logger,
        epoch: int = 0,
        seed_hash: int | None = None,
    ):
        self.config = config
        self.epoch = epoch

        # Validate that every dataset has latents loaded.
        for i, ds in enumerate(config.stroke_datasets):
            if not ds.has_latents:
                raise ValueError(
                    f"stroke_datasets[{i}] (stroke_name='{ds.config.stroke_name}') "
                    f"has no latents loaded. Load with mode='latents' or mode='all'."
                )

        # Validate max_num_params covers all stroke types.
        for i, ds in enumerate(config.stroke_datasets):
            actual = ds.num_params
            if actual > config.max_num_params:
                raise ValueError(
                    f"stroke_datasets[{i}] (stroke_name='{ds.config.stroke_name}') "
                    f"has num_params={actual} which exceeds "
                    f"max_num_params={config.max_num_params}."
                )

        self.effective_seed = (
            config.seed
            if seed_hash is None
            else (config.seed + seed_hash * 2026) & 0xFFFFFFFF
        )

        # Pre-build weight tensor for stroke type sampling.
        if config.stroke_weights is not None:
            self._stroke_weights = torch.tensor(config.stroke_weights, dtype=torch.float32)
        else:
            self._stroke_weights = torch.ones(len(config.stroke_datasets), dtype=torch.float32)

        # Build augments for the initial epoch.
        self._augments = self._build_augments(epoch)

        aug_names = [a["type"] for a in config.augments]
        weights_str = (
            f"[{', '.join(f'{w:.2f}' for w in self._stroke_weights.tolist())}]"
            if config.stroke_weights is not None else "uniform"
        )
        logger.info(
            f"ExampleLearningV2Dataset ready: {config.length} data points, "
            f"{config.num_examples} examples + {config.num_query} queries per point, "
            f"max_num_params={config.max_num_params}, "
            f"{len(config.stroke_datasets)} stroke type(s), "
            f"weights={weights_str}, "
            f"augments={aug_names}"
        )

    def _build_augments(self, epoch: int) -> list[list]:
        """Build one augment instance per (item, augment-slot) for the given epoch.

        The seed incorporates both the item index and the epoch so that each
        epoch produces a fresh set of random augmentations (e.g. a new
        permutation, a new masked slot) while remaining fully reproducible.
        A large prime offset per augment slot keeps seeds distinct from the
        main __getitem__ RNG and from each other.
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
        # self._augments = self._build_augments(epoch)

    def __len__(self) -> int:
        return self.config.length

    def __getitem__(self, index: int):
        """
        Returns:
            stroke_idx:      int
            example_latents: (num_examples, C, H, W)
            example_params:  (num_examples, max_num_params, 4)
            query_latents:   (num_query, C, H, W)
            query_params:    (num_query, max_num_params, 4)
        """
        rng = torch.Generator(device="cpu").manual_seed(
            self.effective_seed + index + self.epoch * self.config.length
        )

        # Pick a stroke dataset for this sample (weighted or uniform).
        stroke_idx = int(
            torch.multinomial(self._stroke_weights, 1, generator=rng).item()
        )
        ds = self.config.stroke_datasets[stroke_idx]

        n = self.config.num_examples + self.config.num_query
        if self.config.stroke_ranges is not None:
            start, end = self.config.stroke_ranges[stroke_idx]
            indices = torch.randint(end - start, (n,), generator=rng) + start
        else:
            indices = torch.randint(len(ds), (n,), generator=rng)

        # Gather latents: (n, C, H, W)
        latents = ds.latent_tensors[indices]

        # Gather params: (n, num_params, 4) then apply augment pipeline
        params = ds.stroke_param_tensors[indices]   # (n, num_params, 4)
        for aug in self._augments[index]:
            params = aug.tensor_forward(params)

        ne = self.config.num_examples
        return (
            stroke_idx,
            latents[:ne],           # example_latents: (num_examples, C, H, W)
            params[:ne],            # example_params:  (num_examples, max_num_params, 4)
            latents[ne:],           # query_latents:   (num_query, C, H, W)
            params[ne:],            # query_params:    (num_query, max_num_params, 4)
        )
