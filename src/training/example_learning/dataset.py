"""
Dataset for the example-based learning task.

Each data point consists of:
  - n-1 example (image, params) pairs drawn from a single stroke dataset
  - 1 query image
  - the query stroke params as the prediction target

All n stroke param vectors in a data point share the same augmentation transform.
"""

import logging
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch.utils.data import Dataset

from src.strokes import StrokeDataset


class ExampleLearningDatasetConfig(BaseModel):
    """
    Configuration for ExampleLearningDataset.
    """

    model_config = {"arbitrary_types_allowed": True}
    name: Literal["example_learning"] = "example_learning"
    stroke_datasets: list[StrokeDataset]
    pad_value: float = -1.0
    num_examples: int
    length: int
    seed: int
    aug_pool_size: int = 500


def pad_params(params: torch.Tensor, param_dim: int, pad_value: float) -> torch.Tensor:
    """
    Pad a batch of params to param_dim using the given pad_value.
    Assumes param_dim is at least as large as the number of params in the input.
    """
    return F.pad(
        params, (0, param_dim - params.shape[1]), mode="constant", value=pad_value
    )


class ExampleLearningDataset(Dataset):
    """
    Few-shot example learning dataset.

    Wraps one or more StrokeDatasets (currently exactly one). Each data point
    samples n indices from the underlying stroke dataset and returns:
      - example_images:  (num_examples, C, H, W)
      - example_params:  (num_examples, param_dim)  — augmented
      - query_image:     (C, H, W)
      - query_params:    (param_dim,)               — augmented consistently

    The augmentation (if provided) is applied to all n param vectors in a
    single batched call so the transform is identical across examples and query.

    Note:
        - RNG is seeded per index for reproducibility across epochs.
    """

    def __init__(
        self,
        config: ExampleLearningDatasetConfig,
        param_dim: int,
        logger: logging.Logger,
        device: torch.device = None,
        apply_augmentation: bool = False,
        max_perm_count: int = None,
        epoch: int = 0,
        seed_hash: int = None,
    ):
        """
        Args:
            config: Dataset configuration including embedded StrokeDatasetConfig(s).
            param_dim: Number of stroke parameter dimensions (must be >= max stroke param_dim).
                       Used as the padded width of all parameter tensors.
            logger: Logger for informational messages.
            device: Device to store tensors on. If None, uses CPU. Pass the
                    training device when num_workers=0 to avoid transfer overhead.
            seed_hash: additional information to inject into rng seeds
        """

        self.config = config
        self.device = device if device is not None else torch.device("cpu")

        self.strokes = [dst.config.stroke for dst in self.config.stroke_datasets]
        for stroke in self.strokes:
            assert stroke.param_dim() <= param_dim, (
                f"Stroke {stroke} has param_dim {stroke.param_dim()} "
                f"which exceeds the configured param_dim {param_dim}."
            )
        self.param_dim: int = param_dim

        logger.info(
            f"ExampleDataset ready: {config.length} data points, "
            f"{config.num_examples} examples per point, param_dim={self.param_dim}"
        )
        self.effective_seed = (
            self.config.seed
            if seed_hash is None
            else (self.config.seed + seed_hash * 2026)  # Current year = Magic number
            & 0xFFFFFFFF
        )
        self.epoch = epoch
        self.apply_augmentation = apply_augmentation
        self.max_perm_count = (
            max_perm_count if max_perm_count is not None else self.param_dim
        )

        # Precompute fixed pool of permutations. A separate seed offset avoids
        # collisions with the per-example RNG used in __getitem__.
        pool_gen = torch.Generator()
        pool_gen.manual_seed((self.effective_seed + 999983) & 0xFFFFFFFF)
        self.perm_pool = torch.stack(
            [
                torch.randperm(param_dim, generator=pool_gen)
                for _ in range(config.aug_pool_size)
            ]
        ).to(self.device)  # (pool_size, param_dim)

    def update_state(
        self,
        epoch: int | None = None,
        apply_augmentation: bool | None = None,
        max_perm_count: int | None = None,
    ):
        if epoch is not None:
            self.epoch = epoch
        if apply_augmentation is not None:
            self.apply_augmentation = apply_augmentation
        if max_perm_count is not None:
            assert (
                0 <= max_perm_count <= self.param_dim
            ), "max_perm_count must be between 0 and param_dim"
            self.max_perm_count = max_perm_count

    def __len__(self) -> int:
        return self.config.length

    def __getitem__(self, index: int):
        """
        Returns:
            example_images: (num_examples, C, H, W)
            example_params: (num_examples, param_dim)
            query_image:    (C, H, W)
            query_params:   (param_dim,)
        """
        per_item_rng = torch.Generator(device="cpu").manual_seed(
            self.effective_seed + index + self.epoch * self.config.length
        )

        # sample a random stroke dataset
        stroke_idx = torch.randint(
            0, len(self.config.stroke_datasets), (1,), generator=per_item_rng
        ).item()
        stroke_dataset = self.config.stroke_datasets[stroke_idx]

        n = self.config.num_examples + 1  # n-1 examples + 1 query

        # Sample n random indices from the stroke dataset. overlaps are ok, since they occur so rarely.
        indices = torch.randint(0, len(stroke_dataset), (n,), generator=per_item_rng)

        # Gather params and images for all n samples
        params = stroke_dataset.stroke_param_tensors[indices]   # (n, param_dim)
        images = stroke_dataset.image_tensors[indices]           # (n, C, H, W)
        mask = torch.ones_like(params, dtype=torch.bool)

        padded_params = pad_params(params, self.param_dim, self.config.pad_value)
        valid_param_mask = pad_params(mask, self.param_dim, 0)

        # randomly permute params across param dimension, applying the same
        # permutation to the validity mask so they stay in sync
        if self.apply_augmentation and self.max_perm_count > 0:
            k = self.max_perm_count
            pool_idx = torch.randint(
                len(self.perm_pool), (1,), generator=per_item_rng
            ).item()
            perm = self.perm_pool[pool_idx]  # (param_dim,)

            # Stack along a new leading dim so both tensors share one permutation
            stacked = torch.stack(
                [padded_params, valid_param_mask.float()]
            )  # (2, n, param_dim)

            if k == self.param_dim:
                # Full aug: apply the pool permutation directly as a complete reordering
                stacked = stacked[:, :, perm]
            else:
                # Ramp: pool selects which k positions participate; a fresh random
                # ordering within those positions is applied via per_item_rng
                positions = perm[:k]  # (k,) — k distinct positions from pool
                inner_perm = torch.randperm(k, generator=per_item_rng).to(
                    positions.device
                )
                result = stacked.clone()
                result[:, :, positions] = stacked[:, :, positions[inner_perm]]
                stacked = result

            padded_params = stacked[0]
            valid_param_mask = stacked[1].bool()

        example_images = images[:-1]    # (num_examples, C, H, W)
        example_params = padded_params[:-1]  # (num_examples, param_dim)
        query_image = images[-1]        # (C, H, W)
        query_params = padded_params[-1]  # (param_dim,)

        return (
            stroke_idx,
            valid_param_mask[-1],
            example_images,
            example_params,
            query_image,
            query_params,
        )
