import logging
import math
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
from .utils import drawsvg_to_pil, vae_decode, vae_encode_rgba

try:
    import drawsvg
except ImportError:  # allow import on environments without cairo
    drawsvg = None

IMAGE_CHANNELS = 4
LATENT_ENCODE_BATCH_SIZE = 64
_SHARD_DIR_FMT = "shard_{:04d}"

StrokeDatasetMode = Literal["images", "latents", "all"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class StrokeDatasetConfig(BaseModel):
    """Configuration for a StrokeDataset.

    The on-disk layout is ``shard_k/{params,images,latents}`` where every
    shard holds exactly ``shard_size`` examples in variant-major order
    (variant 0's examples 0..E-1, then variant 1's, ...).  The alignment
    validator keeps every shard boundary either a whole number of variants
    (``shard_size`` is a multiple of E) or a clean sub-slice of one variant
    (``E`` is a multiple of ``shard_size``), so no shard mixes the tail of
    one variant with the head of the next.

    Two variant modes are supported:

    * **Pipeline mode** (``stroke_names=None``): ``name`` is parsed as a
      pipeline spec (``"circle+fixed(radius)"``), variants are drawn from
      sampling the fixed(...) stage.  Every variant uses the same stroke
      class.
    * **Config-variant mode** (``stroke_names`` is a list): ``name`` is a
      plain display label, and each entry of ``stroke_names`` is its own
      pipeline spec that becomes one variant.  Used e.g. to pack many
      material-icon strokes (``"material_icon name=favorite"``, ...) into
      a single dataset.  All entries must share the same parameter schema
      and must uniformly include or omit a ``fixed(...)`` stage.  Entries
      with a fixed stage combine config variation with per-variant sampled
      fixed params (e.g. ``"material_icon name=favorite+fixed(diameter)"``).

    Save directory is passed separately to ``generate_and_save`` / ``load_from_dir``
    so the same config can be used to write to different locations.
    """

    name: str
    length: int | None = None
    min_examples_per_variant: int
    stroke_names: list[str] | None = None
    seed: int = 42
    image_size: int = 256
    shard_size: int = 2000

    @model_validator(mode="after")
    def _check_constraints(self) -> "StrokeDatasetConfig":
        if self.stroke_names is not None:
            if len(self.stroke_names) == 0:
                raise ValueError("stroke_names must be non-empty.")
            derived = len(self.stroke_names) * self.min_examples_per_variant
            if self.length is None:
                object.__setattr__(self, "length", derived)
            elif self.length != derived:
                raise ValueError(
                    f"length ({self.length}) must equal "
                    f"len(stroke_names) * min_examples_per_variant ({derived})."
                )
            # Enforce uniform "has fixed stage" across entries so the params
            # tensor has a consistent (1+A) axis.  Mixing entries with and
            # without a fixed stage would require a per-variant A, which the
            # storage layout can't express.
            has_fixed = [
                PipelineSpec.parse(s).fixed_stage is not None
                for s in self.stroke_names
            ]
            if len(set(has_fixed)) > 1:
                raise ValueError(
                    "config-variant entries must uniformly include or omit "
                    "a fixed(...) stage; got a mix."
                )
        else:
            if self.length is None:
                raise ValueError(
                    "length is required unless stroke_names is provided."
                )
            if not self.pipeline.implies_single_variant:
                if self.length % self.min_examples_per_variant != 0:
                    raise ValueError(
                        f"length ({self.length}) must be divisible by "
                        f"min_examples_per_variant ({self.min_examples_per_variant})."
                    )
        if self.length % self.shard_size != 0:
            raise ValueError(
                f"length ({self.length}) must be divisible by "
                f"shard_size ({self.shard_size})."
            )
        E = self.examples_per_variant
        S = self.shard_size
        if S >= E:
            if S % E != 0:
                raise ValueError(
                    f"shard_size ({S}) must be a multiple of "
                    f"examples_per_variant ({E}) so shard boundaries align "
                    f"with variant boundaries."
                )
        else:
            if E % S != 0:
                raise ValueError(
                    f"examples_per_variant ({E}) must be a multiple of "
                    f"shard_size ({S}) so shard boundaries align with variant "
                    f"boundaries."
                )
        return self

    @property
    def is_config_variant(self) -> bool:
        return self.stroke_names is not None

    @property
    def examples_per_variant(self) -> int:
        """Pool size per variant. Equals length for single-variant pipelines."""
        if self.is_config_variant:
            return self.min_examples_per_variant
        if self.pipeline.implies_single_variant:
            return self.length
        return self.min_examples_per_variant

    @property
    def num_variants(self) -> int:
        if self.is_config_variant:
            return len(self.stroke_names)
        return self.length // self.examples_per_variant

    @property
    def num_shards(self) -> int:
        return self.length // self.shard_size

    @property
    def pipeline(self) -> PipelineSpec:
        """Pipeline spec parsed from ``name``. Only valid outside config-variant mode."""
        if self.is_config_variant:
            raise ValueError(
                "pipeline is not defined in config-variant mode; "
                "use pipeline_for_variant(v) instead."
            )
        return PipelineSpec.parse(self.name)

    def pipeline_for_variant(self, v: int) -> PipelineSpec:
        """Pipeline spec for variant ``v``.

        Identical across variants outside config-variant mode.
        """
        if self.is_config_variant:
            return PipelineSpec.parse(self.stroke_names[v])
        return self.pipeline

    @property
    def stroke_cls(self) -> type[Stroke]:
        """Stroke class. Only valid outside config-variant mode."""
        return get_stroke_class(self.pipeline.stroke_name)

    def stroke_cls_for_variant(self, v: int) -> type[Stroke]:
        return get_stroke_class(self.pipeline_for_variant(v).stroke_name)

    @property
    def num_augments(self) -> int:
        if self.is_config_variant:
            # Uniform across entries (enforced by validator), so entry 0
            # speaks for all.
            return 1 if self.pipeline_for_variant(0).fixed_stage is not None else 0
        return 1 if self.pipeline.fixed_stage is not None else 0

    def shard_dir(self, shard_idx: int, save_dir: Path) -> Path:
        return save_dir / _SHARD_DIR_FMT.format(shard_idx)

    def save(self, path: Path) -> None:
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f)

    @classmethod
    def load(cls, path: Path) -> "StrokeDatasetConfig":
        with open(path) as f:
            return cls(**yaml.safe_load(f))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class StrokeDataset(Dataset):
    """Dataset of stroke variants, each with a fixed pool of examples.

    Each item corresponds to one variant.  A variant's pool contains
    ``examples_per_variant`` examples all sharing the same fixed parameter
    values (determined by the pipeline's ``fixed(...)`` stage).

    Directory structure (example-sharded, every shard holds ``shard_size``
    examples in variant-major order)::

        save_dir/
        ├── config.yaml
        ├── shard_0000/
        │   ├── params.pt    # (shard_size, 1+A, P, 4) float32
        │   ├── images.npz   # (shard_size, H, W, 4) uint8
        │   └── latents.npz  # (shard_size, 4, H//8, W//8) float32  [optional]
        └── shard_0001/...

    ``__getitem__(i)`` returns variant ``i``'s data.  Model-input params are
    taken from index ``-1`` along the ``1+A`` axis, meaning fixed slots are
    replaced with ``Null`` tokens.  The original params (index ``0``) are
    kept on disk for analysis but not exposed during training.
    """

    CONFIG_FILE = "config.yaml"
    PARAMS_FILE = "params.pt"
    IMAGES_FILE = "images.npz"
    LATENTS_FILE = "latents.npz"
    VARIANTS_FILE = "variants.txt"

    # ------------------------------------------------------------------ #
    # Generation                                                           #
    # ------------------------------------------------------------------ #

    @classmethod
    def generate_and_save(
        cls,
        config: StrokeDatasetConfig,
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
                                          distributed use).  When ``None``
                                          all shards are generated and
                                          ``config.yaml`` is written.  When
                                          provided, the caller is responsible
                                          for those setup steps.
        """
        vae_dev = vae_device or torch.device("cpu")
        indices = shard_indices if shard_indices is not None else list(range(config.num_shards))

        if shard_indices is None:
            save_dir.mkdir(parents=True, exist_ok=True)
            config.save(save_dir / cls.CONFIG_FILE)

        # Resolve param schema.  In config-variant mode we require every
        # variant's stroke class to share the same field layout so the
        # params tensor has a single well-defined (P, 4) slot layout.  In
        # pipeline mode this is trivially true (one stroke class).
        if config.is_config_variant:
            ref_cls = config.stroke_cls_for_variant(0)
            ref_fields = tuple(ref_cls._field_annotations.keys())
            for v in range(config.num_variants):
                fields_v = tuple(
                    config.stroke_cls_for_variant(v)._field_annotations.keys()
                )
                if fields_v != ref_fields:
                    raise ValueError(
                        f"config-variant entries must share the same param "
                        f"schema; variant 0 ({config.stroke_names[0]!r}) has "
                        f"{ref_fields}, variant {v} "
                        f"({config.stroke_names[v]!r}) has {fields_v}."
                    )
            num_params = len(ref_fields)
        else:
            num_params = len(config.stroke_cls._field_annotations)
        A = config.num_augments
        E = config.examples_per_variant
        S = config.shard_size
        H = W = config.image_size

        # Figure out which variants each shard needs and where those examples
        # land inside the shard.  Under the alignment validator every shard
        # either holds whole variants (S >= E) or a clean slice of one
        # variant (S < E), so this plan is trivial but we keep it general for
        # readability.
        #
        # needed_variants[v] = [(shard_idx, e_start, e_end, shard_offset), ...]
        needed_variants: dict[int, list[tuple[int, int, int, int]]] = {}
        for shard_idx in indices:
            flat = shard_idx * S
            end = flat + S
            while flat < end:
                v = flat // E
                v_flat_start = v * E
                chunk_end = min(end, v_flat_start + E)
                e_start = flat - v_flat_start
                e_end = chunk_end - v_flat_start
                shard_offset = flat - shard_idx * S
                needed_variants.setdefault(v, []).append(
                    (shard_idx, e_start, e_end, shard_offset)
                )
                flat = chunk_end

        shard_params: dict[int, torch.Tensor] = {
            i: torch.empty((S, 1 + A, num_params, 4), dtype=torch.float32)
            for i in indices
        }
        shard_images: dict[int, np.ndarray] = {
            i: np.empty((S, H, W, IMAGE_CHANNELS), dtype=np.uint8)
            for i in indices
        }
        # Per-shard variant labels, appended in the order the shard absorbs
        # each variant (variant-major).  For S<E each contributing shard ends
        # up with a single line (the same label repeated across shards); for
        # S>=E each shard has one line per whole variant it contains.
        shard_labels: dict[int, list[str]] = {i: [] for i in indices}

        if config.is_config_variant:
            source_desc = f"{config.num_variants} config-variant entry/entries"
        else:
            source_desc = f"'{config.pipeline.stroke_name}' ({config.num_variants} variant(s))"
        logger.info(
            f"Generating {len(needed_variants)} variant(s) from "
            f"{source_desc} ({E} examples each) into "
            f"{len(indices)} shard(s) (shard_size={S})..."
        )

        for v in tqdm(sorted(needed_variants), desc="Variants", unit="var", leave=False):
            variant_rng = torch.Generator(device="cpu").manual_seed(config.seed + v)
            pipeline_v = config.pipeline_for_variant(v)
            stroke_cls = get_stroke_class(pipeline_v.stroke_name)
            if pipeline_v.fixed_stage is not None:
                variant_state = sample_variant_state(
                    stroke_cls, pipeline_v.fixed_stage, variant_rng,
                )
            else:
                variant_state = VariantState(fixed_slots={})
            variant_label = variant_state.format_label(
                pipeline_v.stroke_name, stroke_cls,
            )

            strokes = stroke_cls.generate(E, variant_rng)
            orig_params, model_params, images_np = _process_variant(
                strokes, variant_state, config.image_size, num_params
            )
            if A == 0:
                variant_params = orig_params.unsqueeze(1)              # (E, 1, P, 4)
            else:
                variant_params = torch.stack(
                    [orig_params, model_params], dim=1,
                )                                                      # (E, 2, P, 4)

            seen_shards: set[int] = set()
            for (shard_idx, e_start, e_end, shard_offset) in needed_variants[v]:
                n = e_end - e_start
                shard_params[shard_idx][shard_offset:shard_offset + n] = variant_params[e_start:e_end]
                shard_images[shard_idx][shard_offset:shard_offset + n] = images_np[e_start:e_end]
                # Append the label once per (variant, shard) pairing.  For
                # S>=E a shard sees each of its variants exactly once; for
                # S<E a shard holds slices of a single variant and also
                # records the label exactly once.
                if shard_idx not in seen_shards:
                    shard_labels[shard_idx].append(variant_label)
                    seen_shards.add(shard_idx)

        for shard_idx in indices:
            shard_dir_ = config.shard_dir(shard_idx, save_dir)
            shard_dir_.mkdir(parents=True, exist_ok=True)
            torch.save(shard_params[shard_idx], shard_dir_ / cls.PARAMS_FILE)
            np.savez_compressed(shard_dir_ / cls.IMAGES_FILE, images=shard_images[shard_idx])
            (shard_dir_ / cls.VARIANTS_FILE).write_text(
                "\n".join(shard_labels[shard_idx]) + "\n"
            )
            if vae is not None:
                latents_np = _encode_images_to_latents(
                    shard_images[shard_idx], vae, vae_dev,
                    reconstruct_error_threshold=reconstruct_error_threshold,
                )
                np.savez_compressed(shard_dir_ / cls.LATENTS_FILE, latents=latents_np)
                logger.info(
                    f"Shard {shard_idx:04d}: saved to {shard_dir_} "
                    f"(latents: {latents_np.shape})"
                )
            else:
                logger.info(f"Shard {shard_idx:04d}: saved to {shard_dir_}")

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
        mode: StrokeDatasetMode = "latents",
        max_examples: int | None = None,
    ) -> "StrokeDataset":
        config = StrokeDatasetConfig.load(save_dir / cls.CONFIG_FILE)
        return cls(
            config, save_dir, logger,
            device=device, mode=mode, max_examples=max_examples,
        )

    def __init__(
        self,
        config: StrokeDatasetConfig,
        save_dir: Path,
        logger: logging.Logger,
        device: torch.device = None,
        mode: StrokeDatasetMode = "latents",
        max_examples: int | None = None,
    ) -> None:
        self.config = config
        self.save_dir = save_dir
        self.mode = mode
        self.device = device or torch.device("cpu")

        E = config.examples_per_variant
        S = config.shard_size
        V = config.num_variants

        total = V * E
        if V == 1:
            # Single-variant: max_examples limits examples within the one variant.
            kept_examples = min(max_examples, total) if max_examples is not None else total
            kept_variants = 1
            actual_E = kept_examples
        else:
            # Multi-variant: floor to the nearest complete variant boundary.
            kept_examples = total if max_examples is None else min(max_examples // E * E, total)
            kept_variants = kept_examples // E
            actual_E = E
        # Under the alignment validator this always evaluates cleanly, but
        # ceil keeps the "shard_size > kept_examples" edge (S=2000, one small
        # variant) working without a special case.
        num_shards_needed = max(1, math.ceil(kept_examples / S))

        params_parts: list[torch.Tensor] = []
        images_parts: list[np.ndarray] = []
        latents_parts: list[np.ndarray] = []
        # Collected variant labels in variant-major order; for S<E the same
        # label appears in every shard slicing that variant, so we dedup
        # adjacent duplicates after concatenation.
        raw_labels: list[str] = []

        for shard_idx in range(num_shards_needed):
            shard_dir_ = config.shard_dir(shard_idx, save_dir)
            params_parts.append(
                torch.load(shard_dir_ / self.PARAMS_FILE, weights_only=True)
            )
            if mode in ("images", "all"):
                images_parts.append(np.load(shard_dir_ / self.IMAGES_FILE)["images"])
            if mode in ("latents", "all"):
                latents_path = shard_dir_ / self.LATENTS_FILE
                if not latents_path.exists():
                    raise FileNotFoundError(
                        f"Latents file not found: {latents_path}. "
                        f"Regenerate the dataset with a VAE to produce latents."
                    )
                latents_parts.append(np.load(latents_path)["latents"])
            variants_path = shard_dir_ / self.VARIANTS_FILE
            if variants_path.exists():
                raw_labels.extend(
                    line for line in variants_path.read_text().splitlines() if line
                )

        # Flat over examples → reshape to (kept_variants, actual_E, ...).
        params_flat = torch.cat(params_parts, dim=0)[:kept_examples]
        self.params = params_flat.view(
            kept_variants, actual_E, *params_flat.shape[1:]
        ).to(self.device)

        if images_parts:
            images_flat = np.concatenate(images_parts, axis=0)[:kept_examples]
            images_np = images_flat.reshape(kept_variants, actual_E, *images_flat.shape[1:])
            self.images = torch.from_numpy(images_np).float().div(255.0).to(self.device)
        else:
            self.images = None

        if latents_parts:
            latents_flat = np.concatenate(latents_parts, axis=0)[:kept_examples]
            latents_np = latents_flat.reshape(kept_variants, actual_E, *latents_flat.shape[1:])
            self.latents = torch.from_numpy(latents_np).to(self.device).clone()
        else:
            self.latents = None

        deduped = _dedup_adjacent(raw_labels) if S < E else raw_labels
        self.variant_labels: list[str] = deduped[:kept_variants]

        logger.info(
            f"Loaded {len(self)} variant(s) × {actual_E} examples from {save_dir} "
            f"(mode={mode!r})"
        )

    def variant_label(self, variant_idx: int) -> str:
        """Fully-resolved pipeline-spec-style label for ``variant_idx``.

        Equals ``config.name`` for single-variant datasets and an expanded
        form (e.g. ``"circle+fixed(radius=0.42)"``) for multi-variant ones.
        Falls back to ``config.name`` if no ``variants.txt`` was found on
        disk (legacy datasets).
        """
        if variant_idx < len(self.variant_labels):
            return self.variant_labels[variant_idx]
        return self.config.name

    def __len__(self) -> int:
        return self.params.shape[0]

    @property
    def examples_per_variant(self) -> int:
        """Actual loaded examples per variant (may be less than config value when max_examples is set)."""
        return self.params.shape[1]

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
        return model_params, self.images[idx], self.latents[idx]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _dedup_adjacent(labels: list[str]) -> list[str]:
    """Collapse runs of identical adjacent labels into one.

    Handles the S<E case where a single variant is spread across multiple
    shards and each shard records the same label.
    """
    out: list[str] = []
    for label in labels:
        if not out or out[-1] != label:
            out.append(label)
    return out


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


def _encode_images_to_latents(
    images_np: np.ndarray,
    vae: Any,
    device: torch.device,
    batch_size: int = LATENT_ENCODE_BATCH_SIZE,
    reconstruct_error_threshold: float | None = 1e-4,
) -> np.ndarray:
    """Encode RGBA uint8 images to VAE latents.

    Images are composited onto a white background before encoding since the
    VAE expects 3-channel RGB input.  The deterministic latent distribution
    mode is used so saved latents are reproducible.

    After encoding each batch, the latents are decoded and the MSE against
    the original composited RGB is checked against
    ``reconstruct_error_threshold``.  A ``ValueError`` is raised immediately
    if the threshold is exceeded, catching misconfigured VAEs or
    preprocessing bugs before the full dataset is written.
    """
    N = images_np.shape[0]
    all_latents: list[np.ndarray] = []
    num_batches = (N + batch_size - 1) // batch_size

    for start in tqdm(range(0, N, batch_size), total=num_batches, desc="Encoding latents", unit="batch"):
        end = min(start + batch_size, N)
        batch_np = images_np[start:end]  # (B, H, W, 4) uint8

        batch = torch.from_numpy(batch_np).float().div(255.0).permute(0, 3, 1, 2).to(device)

        with torch.no_grad():
            latent = vae_encode_rgba(vae, batch, deterministic=True)

            if reconstruct_error_threshold is not None:
                reconstructed = vae_decode(vae, latent)
                alpha = batch[:, 3:4]
                rgb = batch[:, :3] * alpha + (1.0 - alpha)
                mse = torch.nn.functional.mse_loss(reconstructed, rgb).item()
                if mse > reconstruct_error_threshold:
                    raise ValueError(
                        f"VAE reconstruction MSE {mse:.6f} exceeds threshold "
                        f"{reconstruct_error_threshold} at batch [{start}:{end}]. "
                        f"Check that the correct VAE model is being used and that "
                        f"image preprocessing matches its expected input format."
                    )

        all_latents.append(latent.cpu().numpy())

    return np.concatenate(all_latents, axis=0).astype(np.float32)
