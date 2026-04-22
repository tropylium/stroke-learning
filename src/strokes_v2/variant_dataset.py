import logging
import math
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from pydantic import BaseModel, model_validator
from torch.utils.data import Dataset
from tqdm import tqdm

from .pipeline import PipelineSpec, VariantState, sample_variant_state
from .stroke import Stroke, get_stroke_class
from .stroke_dataset import _encode_images_to_latents
from .stroke_params import StrokeParameter
from .utils import drawsvg_to_pil

try:
    import drawsvg
except ImportError:
    drawsvg = None

IMAGE_CHANNELS = 4
_SHARD_DIR_FMT = "shard_{:04d}"

VariantDatasetMode = Literal["images", "latents", "all"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class VariantDatasetConfig(BaseModel):
    """Configuration for a VariantDataset.

    Unlike ``StrokeDatasetConfig``, the save directory is not part of the
    config — it is passed separately to ``generate_and_save`` and
    ``load_from_dir`` so the same config can be used to write to different
    locations.

    Params are stored with shape ``(N, E, 1+A, P, 4)`` where:
      N = num_variants (per shard),  E = examples_per_variant,
      A = 1 if the pipeline has a fixed stage else 0,
      P = stroke's natural param count,  4 = param tensor width.
    Images/latents are stored flat as ``(N*E, ...)`` and reshaped on load.
    """
    pipeline_spec: str
    length: int
    min_examples_per_variant: int
    seed: int = 42
    image_size: int = 256
    shard_size: int = 100  # variants per shard

    @model_validator(mode="after")
    def _check_divisibility(self) -> "VariantDatasetConfig":
        if not self.pipeline.implies_single_variant:
            if self.length % self.min_examples_per_variant != 0:
                raise ValueError(
                    f"length ({self.length}) must be divisible by "
                    f"min_examples_per_variant ({self.min_examples_per_variant})."
                )
        return self

    @property
    def examples_per_variant(self) -> int:
        """Pool size per variant. Equals length for single-variant pipelines."""
        if self.pipeline.implies_single_variant:
            return self.length
        return self.min_examples_per_variant

    @property
    def num_variants(self) -> int:
        return self.length // self.examples_per_variant

    @property
    def pipeline(self) -> PipelineSpec:
        return PipelineSpec.parse(self.pipeline_spec)

    @property
    def stroke_cls(self) -> type[Stroke]:
        return get_stroke_class(self.pipeline.stroke_name)

    @property
    def num_augments(self) -> int:
        return 1 if self.pipeline.fixed_stage is not None else 0

    @property
    def num_shards(self) -> int:
        return math.ceil(self.num_variants / self.shard_size)

    def shard_length(self, shard_idx: int) -> int:
        """Number of variants in shard ``shard_idx`` (last shard may be smaller)."""
        start = shard_idx * self.shard_size
        return min(self.shard_size, self.num_variants - start)

    def shard_dir(self, shard_idx: int, save_dir: Path) -> Path:
        return save_dir / _SHARD_DIR_FMT.format(shard_idx)

    def save(self, path: Path) -> None:
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f)

    @classmethod
    def load(cls, path: Path) -> "VariantDatasetConfig":
        with open(path) as f:
            return cls(**yaml.safe_load(f))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class VariantDataset(Dataset):
    """Dataset of stroke variants, each with a fixed pool of examples.

    Each item in the dataset corresponds to one variant. The variant's pool
    contains ``examples_per_variant`` examples all sharing the same fixed
    parameter values (as determined by the pipeline's ``fixed(...)`` stage).

    Directory structure::

        save_dir/
        ├── config.yaml
        ├── shard_0000/
        │   ├── params.pt     # (N, E, 1+A, P, 4) float32
        │   ├── images.npz    # (N*E, H, W, 4) uint8
        │   └── latents.npz   # (N*E, 4, H//8, W//8) float32  [optional]
        └── shard_0001/
            └── ...

    ``__getitem__(i)`` returns one variant's data. Model-input params are
    always returned (index ``-1`` along the ``1+A`` axis), meaning fixed slots
    are replaced with ``Null`` tokens. The original params (index ``0``) are
    stored on disk for analysis but not exposed during training.
    """

    CONFIG_FILE = "config.yaml"
    PARAMS_FILE = "params.pt"
    IMAGES_FILE = "images.npz"
    LATENTS_FILE = "latents.npz"

    # ------------------------------------------------------------------ #
    # Generation                                                           #
    # ------------------------------------------------------------------ #

    @classmethod
    def generate_and_save(
        cls,
        config: VariantDatasetConfig,
        save_dir: Path,
        logger: logging.Logger,
        vae: Any = None,
        vae_device: torch.device = None,
        reconstruct_error_threshold: float = 1e-4,
        shard_indices: list[int] | None = None,
    ) -> None:
        """Generate variants and save them to ``save_dir`` one shard at a time.

        Args:
            config:                       Dataset configuration.
            save_dir:                     Root directory to write to.
            logger:                       Logger for progress messages.
            vae:                          Optional VAE for latent encoding.
            vae_device:                   Device for VAE inference.
            reconstruct_error_threshold:  Max MSE for VAE round-trip check.
            shard_indices:                Subset of shards to generate (for
                                          distributed use). When ``None`` all
                                          shards are generated and ``config.yaml``
                                          is written. When provided the caller
                                          is responsible for those setup steps.
        """
        vae_dev = vae_device or torch.device("cpu")
        indices = shard_indices if shard_indices is not None else list(range(config.num_shards))

        if shard_indices is None:
            save_dir.mkdir(parents=True, exist_ok=True)
            config.save(save_dir / cls.CONFIG_FILE)

        stroke_cls = config.stroke_cls
        pipeline = config.pipeline
        fixed_stage = pipeline.fixed_stage
        num_params = len(stroke_cls._field_annotations)
        A = config.num_augments
        E = config.examples_per_variant

        logger.info(
            f"Generating {config.num_variants} variant(s) of "
            f"'{pipeline.stroke_name}' ({E} examples each) "
            f"across {len(indices)} shard(s)..."
        )

        for shard_idx in indices:
            shard_variants = config.shard_length(shard_idx)
            shard_dir = config.shard_dir(shard_idx, save_dir)
            shard_dir.mkdir(parents=True, exist_ok=True)

            shard_params: list[torch.Tensor] = []   # each (E, 1+A, P, 4)
            shard_images: list[np.ndarray] = []      # each (E, H, W, 4)

            for v in tqdm(
                range(shard_variants),
                desc=f"Shard {shard_idx:04d}",
                unit="variant",
                leave=False,
            ):
                global_variant_idx = shard_idx * config.shard_size + v
                variant_rng = torch.Generator(device="cpu").manual_seed(
                    config.seed + global_variant_idx
                )

                if fixed_stage is not None:
                    variant_state = sample_variant_state(stroke_cls, fixed_stage, variant_rng)
                else:
                    variant_state = VariantState(fixed_slots={})

                strokes = stroke_cls.generate(E, variant_rng)
                orig_params, model_params, images = _process_variant(
                    strokes, variant_state, config.image_size, num_params
                )

                # orig_params:  (E, P, 4)
                # model_params: (E, P, 4)
                if A == 0:
                    variant_params = orig_params.unsqueeze(1)           # (E, 1, P, 4)
                else:
                    variant_params = torch.stack(
                        [orig_params, model_params], dim=1
                    )                                                     # (E, 2, P, 4)

                shard_params.append(variant_params)
                shard_images.append(images)

            # (shard_variants, E, 1+A, P, 4)
            params_tensor = torch.stack(shard_params)
            # (shard_variants * E, H, W, 4)
            images_np = np.concatenate(shard_images, axis=0)

            assert params_tensor.shape == (shard_variants, E, 1 + A, num_params, 4)
            assert images_np.shape == (shard_variants * E, config.image_size, config.image_size, IMAGE_CHANNELS)

            torch.save(params_tensor, shard_dir / cls.PARAMS_FILE)
            np.savez_compressed(shard_dir / cls.IMAGES_FILE, images=images_np)
            logger.info(f"Shard {shard_idx:04d}: {shard_variants} variant(s) saved to {shard_dir}")

            if vae is not None:
                logger.info(f"Shard {shard_idx:04d}: encoding {len(images_np)} images to latents...")
                latents_np = _encode_images_to_latents(
                    images_np, vae, vae_dev,
                    reconstruct_error_threshold=reconstruct_error_threshold,
                )
                np.savez_compressed(shard_dir / cls.LATENTS_FILE, latents=latents_np)
                logger.info(f"Shard {shard_idx:04d}: latents saved (shape: {latents_np.shape})")

        if shard_indices is None:
            logger.info(f"Dataset saved to {save_dir}")

    # ------------------------------------------------------------------ #
    # Loading                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def load_from_dir(
        cls,
        save_dir: Path,
        logger: logging.Logger,
        device: torch.device = None,
        mode: VariantDatasetMode = "latents",
        max_variants: int | None = None,
        selection_seed: int | None = None,
    ) -> "VariantDataset":
        config = VariantDatasetConfig.load(save_dir / cls.CONFIG_FILE)
        return cls(config, save_dir, logger, device=device, mode=mode,
                   max_variants=max_variants, selection_seed=selection_seed)

    def __init__(
        self,
        config: VariantDatasetConfig,
        save_dir: Path,
        logger: logging.Logger,
        device: torch.device = None,
        mode: VariantDatasetMode = "latents",
        max_variants: int | None = None,
        selection_seed: int | None = None,
    ) -> None:
        self.config = config
        self.save_dir = save_dir
        self.mode = mode
        self.device = device or torch.device("cpu")

        E = config.examples_per_variant
        total_shards = config.num_shards

        if max_variants is None:
            shards_to_load = list(range(total_shards))
        else:
            k = min(math.ceil(max_variants / config.shard_size), total_shards)
            if selection_seed is None:
                shards_to_load = list(range(k))
            else:
                rng = random.Random(selection_seed)
                shards_to_load = sorted(rng.sample(range(total_shards), k))

        params_parts: list[torch.Tensor] = []
        images_parts: list[np.ndarray] = []
        latents_parts: list[np.ndarray] = []

        for shard_idx in shards_to_load:
            shard_dir = config.shard_dir(shard_idx, save_dir)
            shard_variants = config.shard_length(shard_idx)

            # params: (shard_variants, E, 1+A, P, 4)
            params_parts.append(torch.load(shard_dir / self.PARAMS_FILE, weights_only=True))

            if mode in ("images", "all"):
                images_np = np.load(shard_dir / self.IMAGES_FILE)["images"]
                images_parts.append(
                    images_np.reshape(shard_variants, E, *images_np.shape[1:])
                )

            if mode in ("latents", "all"):
                latents_path = shard_dir / self.LATENTS_FILE
                if not latents_path.exists():
                    raise FileNotFoundError(
                        f"Latents file not found: {latents_path}. "
                        f"Regenerate the dataset with a VAE to produce latents."
                    )
                latents_np = np.load(latents_path)["latents"]
                latents_parts.append(
                    latents_np.reshape(shard_variants, E, *latents_np.shape[1:])
                )

        # (total_variants, E, 1+A, P, 4) — model input is index -1 along dim 2
        self.params = torch.cat(params_parts, dim=0).to(self.device)

        if max_variants is not None:
            self.params = self.params[:max_variants]

        if images_parts:
            images_np = np.concatenate(images_parts, axis=0)
            if max_variants is not None:
                images_np = images_np[:max_variants]
            self.images = torch.from_numpy(images_np).float().div(255.0).to(self.device)
        else:
            self.images = None

        if latents_parts:
            latents_np = np.concatenate(latents_parts, axis=0)
            if max_variants is not None:
                latents_np = latents_np[:max_variants]
            self.latents = torch.from_numpy(latents_np).to(self.device)
        else:
            self.latents = None

        logger.info(
            f"Loaded {len(self)} variant(s) × {E} examples from {save_dir} "
            f"(mode={mode!r})"
        )

    def __len__(self) -> int:
        return self.params.shape[0]

    @property
    def num_params(self) -> int:
        """Number of model-input parameter slots (P axis of ``params``)."""
        return self.params.shape[-2]

    @property
    def has_latents(self) -> bool:
        return self.latents is not None

    def __getitem__(self, idx: int):
        # model_params: (E, P, 4) — fixed slots replaced with Null
        model_params = self.params[idx, :, -1, :, :]

        if self.mode == "images":
            return model_params, self.images[idx]
        if self.mode == "latents":
            return model_params, self.latents[idx]
        # "all"
        return model_params, self.images[idx], self.latents[idx]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _process_variant(
    strokes: list[Stroke],
    variant_state: VariantState,
    image_size: int,
    num_params: int,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Process one variant's strokes into param tensors and rendered images.

    Returns:
        orig_params:  (E, P, 4) — full params with variant values applied
        model_params: (E, P, 4) — fixed slots replaced with Null
        images:       (E, H, W, 4) uint8 RGBA
    """
    import drawsvg as dsvg

    orig_list, model_list, image_list = [], [], []
    for stroke in strokes:
        full_stroke, model_params = variant_state.apply_to_stroke(stroke)

        drawing = dsvg.Drawing(image_size, image_size)
        full_stroke.draw(drawing)
        pil_img = drawsvg_to_pil(drawing).convert("RGBA")
        image_list.append(np.array(pil_img))

        orig_list.append(full_stroke.to_tensor())
        model_list.append(torch.stack([p.to_tensor() for p in model_params]))

    orig_params  = torch.stack(orig_list)   # (E, P, 4)
    model_params = torch.stack(model_list)  # (E, P, 4)
    images       = np.stack(image_list)     # (E, H, W, 4)
    return orig_params, model_params, images
