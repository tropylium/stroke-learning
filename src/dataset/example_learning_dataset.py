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
from pydantic import BaseModel
from torch.utils.data import Dataset

from .stroke_dataset import StrokeDataset


class ExampleLearningDatasetConfig(BaseModel):
    """
    Configuration for ExampleLearningDataset.
    """

    model_config = {"arbitrary_types_allowed": True}
    name: Literal["example_learning"] = "example_learning"

    stroke_datasets: list[StrokeDataset]
    num_examples: int
    length: int
    seed: int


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
        - Currently only a single stroke dataset is supported; the list API
          is kept for forward compatibility with multi-stroke datasets.
    """

    def __init__(
        self,
        config: ExampleLearningDatasetConfig,
        logger: logging.Logger,
        device: torch.device = None,
        apply_augmentation: bool = False,
        epoch: int = 0,
        seed_hash: int = None,
    ):
        """
        Args:
            config: Dataset configuration including embedded StrokeDatasetConfig(s).
            logger: Logger for informational messages.
            augmentation: Optional augmentation applied consistently to all param
                          vectors in each data point.
            device: Device to store tensors on. If None, uses CPU. Pass the
                    training device when num_workers=0 to avoid transfer overhead.
            seed_hash: additional information to inject into rng seeds
        """
        assert len(config.stroke_datasets) == 1, (
            "Multi-stroke ExampleDataset is not yet supported. "
            "Provide exactly one StrokeDatasetConfig."
        )

        self.config = config
        self.device = device if device is not None else torch.device("cpu")

        self.param_dim: int = self.config.stroke_datasets[0].config.stroke.param_dim()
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

    def update_state(
        self, epoch: int | None = None, apply_augmentation: bool | None = None
    ):
        if epoch is not None:
            self.epoch = epoch
        if apply_augmentation is not None:
            self.apply_augmentation = apply_augmentation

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
        idx = torch.randint(
            0, len(self.config.stroke_datasets), (1,), generator=per_item_rng
        ).item()
        stroke_dataset = self.config.stroke_datasets[idx]

        n = self.config.num_examples + 1  # n-1 examples + 1 query

        # Sample n random indices from the stroke dataset. overlaps are ok, since they occur so rarely.
        indices = torch.randint(0, len(stroke_dataset), (n,), generator=per_item_rng)

        # Gather params and images for all n samples
        params = stroke_dataset.stroke_param_tensors[indices]   # (n, param_dim)
        images = stroke_dataset.image_tensors[indices]           # (n, C, H, W)

        # randomly permute params across param dimension
        if self.apply_augmentation:
            params = params[:, torch.randperm(params.shape[1], generator=per_item_rng)]

        example_images = images[:-1]    # (num_examples, C, H, W)
        example_params = params[:-1]    # (num_examples, param_dim)
        query_image = images[-1]        # (C, H, W)
        query_params = params[-1]       # (param_dim,)

        return example_images, example_params, query_image, query_params
