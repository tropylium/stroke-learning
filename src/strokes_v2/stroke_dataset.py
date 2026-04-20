import logging
import math
import random
from pathlib import Path
from typing import Any, Literal

import drawsvg
import numpy as np
import torch
import yaml
from pydantic import BaseModel
from torch.utils.data import Dataset
from tqdm import tqdm

from .stroke import Stroke, get_stroke_class
from .utils import drawsvg_to_pil, vae_decode, vae_encode_rgba

IMAGE_TYPE = "RGBA"
IMAGE_CHANNELS = 4
LATENT_ENCODE_BATCH_SIZE = 64

# Controls which arrays are loaded into memory and returned by __getitem__.
#   "images"  — only images (params, image)
#   "latents" — only latents (params, latent); raises if latents.npz is absent
#   "all"     — both         (params, image, latent); raises if latents.npz is absent
StrokeDatasetMode = Literal["images", "latents", "all"]

_SHARD_DIR_FMT = "shard_{:04d}"


def stroke_name_to_dir(stroke_name: str) -> str:
    """Convert a stroke name string to a canonical directory name.

    The registry name is kept first; any ``key=value`` config pairs are sorted
    alphabetically for a stable canonical order, then joined back with spaces:

        "circle"              → "circle"
        "shape t=square"      → "shape t=square"
        "line b=foo a=1"      → "line a=1 b=foo"   (pairs sorted alphabetically)
    """
    parts = stroke_name.split()
    registry_name = parts[0]
    kv_pairs = sorted(parts[1:])
    return " ".join([registry_name] + kv_pairs)


class StrokeDatasetConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    save_dir: Path
    stroke_name: str   # registry key, e.g. "circle" or "shape t=square"
    length: int
    seed: int
    image_size: int
    shard_size: int = 2000

    @property
    def num_shards(self) -> int:
        return math.ceil(self.length / self.shard_size)

    @property
    def stroke_cls(self) -> type[Stroke]:
        """Return the fully-configured stroke class for this dataset.

        For plain names (``"circle"``) returns the registered class.
        For parameterised names (``"shape t=square"``) returns a lazily-created
        dynamic subclass with the config baked in.
        """
        return get_stroke_class(self.stroke_name)

    def shard_dir(self, shard_idx: int) -> Path:
        return self.save_dir / _SHARD_DIR_FMT.format(shard_idx)

    def shard_length(self, shard_idx: int) -> int:
        """Number of examples in shard `shard_idx` (last shard may be smaller)."""
        start = shard_idx * self.shard_size
        return min(self.shard_size, self.length - start)

    @classmethod
    def load(cls, config_path: Path) -> "StrokeDatasetConfig":
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        config["save_dir"] = Path(config["save_dir"])
        return cls(**config)

    def to_dict(self) -> dict:
        """Return a plain serializable dict (suitable for OmegaConf / YAML)."""
        d = self.model_dump()
        d["save_dir"] = str(self.save_dir)
        return d

    def save(self, config_path: Path) -> None:
        with open(config_path, "w") as f:
            yaml.dump(self.to_dict(), f)


class StrokeDataset(Dataset):
    """
    Dataset of stroke parameter tensors and their rendered images for a single
    stroke type. Data is stored in fixed-size shards and loaded eagerly.

    Directory structure:
        save_dir/
        ├── config.yaml
        ├── shard_0000/
        │   ├── params.pt     # (≤shard_size, num_params, 4)
        │   ├── images.npz    # (≤shard_size, H, W, 4) uint8
        │   └── latents.npz   # (≤shard_size, 4, H//8, W//8)  [optional]
        ├── shard_0001/
        │   └── ...

    Partial loading
    ---------------
    ``max_examples`` limits how many examples are loaded (rounded up to whole
    shards, then truncated exactly).  ``selection_seed`` controls which shards
    are chosen:

        load_from_dir(save_dir, logger, max_examples=4000)
        # → first 2 shards (lowest indices, deterministic)

        load_from_dir(save_dir, logger, max_examples=4000, selection_seed=7)
        # → 2 shards sampled randomly with seed 7
    """

    CONFIG_FILE = "config.yaml"
    PARAMS_FILE = "params.pt"
    IMAGES_FILE = "images.npz"
    LATENTS_FILE = "latents.npz"

    @classmethod
    def load_from_dir(
        cls,
        save_dir: Path,
        logger: logging.Logger,
        device: torch.device = None,
        input_config: StrokeDatasetConfig = None,
        mode: "StrokeDatasetMode" = "images",
        max_examples: int | None = None,
        selection_seed: int | None = None,
    ) -> "StrokeDataset":
        """Load a stroke dataset from a directory.

        Args:
            save_dir:       Directory containing the saved dataset.
            logger:         Logger for informational messages.
            device:         Device to load tensors onto (default: CPU).
            input_config:   Optional config to validate against the saved one.
            mode:           Which arrays to load — "images", "latents", or "all".
            max_examples:   Load at most this many examples.
            selection_seed: When set, randomly sample the required shards instead
                            of taking the lowest-indexed ones.
        """
        config = StrokeDatasetConfig.load(save_dir / cls.CONFIG_FILE)
        if input_config is not None and config != input_config:
            raise ValueError(
                f"Input config does not match loaded config:\n"
                f"  expected: {input_config}\n"
                f"  loaded:   {config}"
            )
        return cls(config, logger, device, mode=mode,
                   max_examples=max_examples, selection_seed=selection_seed)

    @classmethod
    def generate_and_save(
        cls,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
        vae: Any = None,
        vae_device: torch.device = None,
        reconstruct_error_threshold: float = 1e-4,
        shard_indices: list[int] | None = None,
    ) -> None:
        """Generate a new stroke dataset and save it to disk one shard at a time.

        Args:
            config:                       Dataset configuration.
            logger:                       Logger for informational messages.
            vae:                          Optional frozen AutoencoderKL (or compatible) VAE.
                                          When provided, images are encoded to latents and
                                          saved alongside the image data.
            vae_device:                   Device the VAE lives on. Defaults to CPU if not given.
            reconstruct_error_threshold:  Maximum acceptable per-batch MSE between the original
                                          composited RGB images and the VAE round-trip
                                          reconstructions. Raises ``ValueError`` immediately if
                                          exceeded.
            shard_indices:                Subset of shard indices to generate. When None, all
                                          shards are generated and the config is saved. When
                                          provided (e.g. for distributed generation), the caller
                                          is responsible for saving the config and creating
                                          ``save_dir`` before calling this method.
        """
        save_dir = config.save_dir
        if shard_indices is None:
            save_dir.mkdir(parents=True, exist_ok=True)
            config.save(save_dir / cls.CONFIG_FILE)

        stroke_cls = config.stroke_cls
        num_params = len(stroke_cls._field_annotations)
        vae_dev = vae_device or torch.device("cpu")

        indices = shard_indices if shard_indices is not None else list(range(config.num_shards))

        logger.info(
            f"Generating {len(indices)} shard(s) of '{config.stroke_name}' "
            f"(up to {config.shard_size} strokes each)..."
        )

        for shard_idx in indices:
            shard_size = config.shard_length(shard_idx)
            shard_dir = config.shard_dir(shard_idx)
            shard_dir.mkdir(parents=True, exist_ok=True)

            # Per-shard seed so shards can be generated in any order or in parallel.
            rng = torch.Generator(device="cpu").manual_seed(config.seed + shard_idx)
            logger.info(f"Shard {shard_idx:04d}: generating {shard_size} strokes...")
            strokes, images = _generate_strokes_and_images(
                stroke_cls, shard_size, config.image_size, rng
            )

            param_tensor = stroke_cls.batch_to_tensor(strokes)
            assert param_tensor.shape == (shard_size, num_params, 4)

            images_np = np.stack([np.array(img) for img in images])
            assert images_np.shape == (shard_size, config.image_size, config.image_size, IMAGE_CHANNELS)
            assert images_np.dtype == np.uint8

            torch.save(param_tensor, shard_dir / cls.PARAMS_FILE)
            np.savez_compressed(shard_dir / cls.IMAGES_FILE, images=images_np)
            logger.info(f"Shard {shard_idx:04d}: params + images saved to {shard_dir}")

            if vae is not None:
                logger.info(f"Shard {shard_idx:04d}: encoding {shard_size} images to VAE latents...")
                latents_np = _encode_images_to_latents(
                    images_np, vae, vae_dev,
                    reconstruct_error_threshold=reconstruct_error_threshold,
                )
                np.savez_compressed(shard_dir / cls.LATENTS_FILE, latents=latents_np)
                logger.info(f"Shard {shard_idx:04d}: latents saved (shape: {latents_np.shape})")

        if shard_indices is None:
            logger.info(f"Dataset saved to {save_dir}")

    def __init__(
        self,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
        device: torch.device = None,
        mode: "StrokeDatasetMode" = "images",
        max_examples: int | None = None,
        selection_seed: int | None = None,
    ):
        """Load a stroke dataset into memory.

        Args:
            config:         Dataset configuration.
            logger:         Logger for informational messages.
            device:         Device to load tensors onto (default: CPU).
            mode:           Which arrays to load and return from ``__getitem__``.
            max_examples:   Load at most this many examples.
            selection_seed: Shard selection seed (see class docstring).
        """
        self.config = config
        self.mode = mode
        self.device = device if device is not None else torch.device("cpu")

        stroke_cls = config.stroke_cls
        num_params = len(stroke_cls._field_annotations)
        total_shards = config.num_shards

        # Decide which shards to load
        if max_examples is None:
            shards_to_load = list(range(total_shards))
        else:
            k = min(math.ceil(max_examples / config.shard_size), total_shards)
            if selection_seed is None:
                shards_to_load = list(range(k))
            else:
                rng = random.Random(selection_seed)
                shards_to_load = sorted(rng.sample(range(total_shards), k))

        param_parts: list[torch.Tensor] = []
        image_parts: list[np.ndarray] = []
        latent_parts: list[np.ndarray] = []

        for shard_idx in shards_to_load:
            shard_dir = config.shard_dir(shard_idx)
            shard_len = config.shard_length(shard_idx)

            p = torch.load(
                shard_dir / self.PARAMS_FILE,
                map_location="cpu",
                weights_only=True,
            )
            assert p.shape == (shard_len, num_params, 4), (
                f"Shard {shard_idx}: expected params ({shard_len}, {num_params}, 4), got {p.shape}"
            )
            param_parts.append(p)

            if mode in ("images", "all"):
                img = np.load(shard_dir / self.IMAGES_FILE)["images"]
                assert img.shape == (shard_len, config.image_size, config.image_size, IMAGE_CHANNELS)
                image_parts.append(img)

            if mode in ("latents", "all"):
                latents_path = shard_dir / self.LATENTS_FILE
                if not latents_path.exists():
                    raise FileNotFoundError(
                        f"Dataset mode='{mode}' requires latents.npz but it was not found at "
                        f"{latents_path}. Re-run create_stroke_dataset.py to generate latents."
                    )
                latent_parts.append(np.load(latents_path)["latents"])

        params_all = torch.cat(param_parts, dim=0)
        images_all = np.concatenate(image_parts, axis=0) if image_parts else None
        latents_all = np.concatenate(latent_parts, axis=0) if latent_parts else None

        # Truncate to exact max_examples
        if max_examples is not None and max_examples < len(params_all):
            params_all = params_all[:max_examples]
            if images_all is not None:
                images_all = images_all[:max_examples]
            if latents_all is not None:
                latents_all = latents_all[:max_examples]

        self._length = len(params_all)
        self.stroke_param_tensors: torch.Tensor = params_all.to(self.device)

        if images_all is not None:
            self.image_tensors: torch.Tensor | None = (
                torch.from_numpy(images_all).permute(0, 3, 1, 2).to(self.device).float() / 255.0
            )
        else:
            self.image_tensors = None

        if latents_all is not None:
            self.latent_tensors: torch.Tensor | None = torch.from_numpy(latents_all).to(self.device)
        else:
            self.latent_tensors = None

        if len(shards_to_load) < total_shards:
            shard_desc = f"shards {shards_to_load} of {total_shards}"
        else:
            shard_desc = f"all {total_shards} shard(s)"

        parts = [f"params: {self.stroke_param_tensors.shape}"]
        if self.image_tensors is not None:
            parts.append(f"images: {self.image_tensors.shape}")
        if self.latent_tensors is not None:
            parts.append(f"latents: {self.latent_tensors.shape}")
        logger.info(
            f"Dataset loaded [{mode}, {shard_desc}]: "
            f"{self._length} examples ({', '.join(parts)})"
        )

    @property
    def num_params(self) -> int:
        return self.stroke_param_tensors.shape[1]

    @property
    def has_latents(self) -> bool:
        return self.latent_tensors is not None

    def __len__(self) -> int:
        return self._length

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a tuple determined by the dataset mode.

        Returns:
            mode="images":  (stroke_params, image)
            mode="latents": (stroke_params, latent)
            mode="all":     (stroke_params, image, latent)

        Where:
            stroke_params: (num_params, 4) — structured parameter tensor
            image:         (4, H, W) float in [0, 1]
            latent:        (4, H//8, W//8) float
        """
        params = self.stroke_param_tensors[index]
        if self.mode == "images":
            return params, self.image_tensors[index]
        if self.mode == "latents":
            return params, self.latent_tensors[index]
        return params, self.image_tensors[index], self.latent_tensors[index]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _generate_strokes_and_images(
    stroke_cls: type[Stroke],
    num: int,
    image_size: int,
    rng: torch.Generator,
) -> tuple[list[Stroke], list]:
    """Generate stroke instances and their rendered RGBA PIL images."""
    strokes = stroke_cls.generate(num, rng)
    images = []
    for stroke in tqdm(strokes, desc="Rendering strokes to PIL images", unit="img"):
        drawing = drawsvg.Drawing(image_size, image_size)
        stroke.draw(drawing)
        images.append(drawsvg_to_pil(drawing).convert(IMAGE_TYPE))
    return strokes, images


def _encode_images_to_latents(
    images_np: np.ndarray,
    vae: Any,
    device: torch.device,
    batch_size: int = LATENT_ENCODE_BATCH_SIZE,
    reconstruct_error_threshold: float | None = 1e-4,
) -> np.ndarray:
    """Encode RGBA uint8 images to VAE latents.

    Images are composited onto a white background before encoding since the VAE
    expects 3-channel RGB input. The deterministic latent distribution mode is
    used (rather than a stochastic sample) so that saved latents are
    reproducible.

    After encoding each batch, the latents are decoded and the MSE against the
    original composited RGB is checked against ``reconstruct_error_threshold``.
    A ``ValueError`` is raised immediately if the threshold is exceeded, catching
    misconfigured VAEs or preprocessing bugs before the full dataset is written.

    Args:
        images_np:                    (N, H, W, 4) uint8 RGBA array.
        vae:                          Frozen AutoencoderKL (or compatible) in eval mode.
        device:                       Device the VAE lives on.
        batch_size:                   Number of images to encode per forward pass.
        reconstruct_error_threshold:  Maximum MSE between original and reconstructed RGB.
                                      Set to ``None`` to skip the check.

    Returns:
        (N, 4, H//8, W//8) float32 array of scaled latents.
    """
    N = images_np.shape[0]
    all_latents: list[np.ndarray] = []
    num_batches = (N + batch_size - 1) // batch_size

    for start in tqdm(range(0, N, batch_size), total=num_batches, desc="Encoding latents", unit="batch"):
        end = min(start + batch_size, N)
        batch_np = images_np[start:end]  # (B, H, W, 4) uint8

        # uint8 → float [0, 1], NHWC → NCHW
        batch = torch.from_numpy(batch_np).float().div(255.0).permute(0, 3, 1, 2).to(device)

        with torch.no_grad():
            latent = vae_encode_rgba(vae, batch, deterministic=True)

            if reconstruct_error_threshold is not None:
                reconstructed = vae_decode(vae, latent)
                # Compare against the white-composited RGB that was fed to the encoder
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
