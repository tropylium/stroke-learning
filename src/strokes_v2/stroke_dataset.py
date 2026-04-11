import logging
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


class StrokeDatasetConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    save_dir: Path
    stroke_name: str   # registry key, e.g. "circle"
    length: int
    seed: int
    image_size: int

    @property
    def stroke_cls(self) -> type[Stroke]:
        return get_stroke_class(self.stroke_name)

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
    stroke type.

    All data is stored in memory for fast access and persisted to disk for
    reproducibility across runs. Images are always RGBA.

    Directory structure:
        save_dir/
        ├── config.yaml       # Dataset configuration
        ├── params.pt         # Stroke parameters (N, num_params, 4)
        └── images.npz        # Rendered images (N, H, W, 4) uint8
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
    ) -> "StrokeDataset":
        """Load a stroke dataset from a directory.

        Args:
            save_dir: Directory containing the saved dataset.
            logger: Logger for informational messages.
            device: Device to load tensors onto (default: CPU).
            input_config: Optional config to validate against the saved one.
            mode: Which arrays to load — "images", "latents", or "all".
        """
        config = StrokeDatasetConfig.load(save_dir / cls.CONFIG_FILE)
        if input_config is not None and config != input_config:
            raise ValueError(
                f"Input config does not match loaded config:\n"
                f"  expected: {input_config}\n"
                f"  loaded:   {config}"
            )
        return cls(config, logger, device, mode=mode)

    @classmethod
    def generate_and_save(
        cls,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
        vae: Any = None,
        vae_device: torch.device = None,
        reconstruct_error_threshold: float = 1e-4,
    ) -> None:
        """Generate a new stroke dataset and save it to disk.

        Args:
            config:                       Dataset configuration.
            logger:                       Logger for informational messages.
            vae:                          Optional frozen AutoencoderKL (or compatible) VAE.
                                          When provided, each rendered image is encoded to a
                                          latent and saved as ``latents.npz`` alongside the
                                          image data. The VAE should already be in eval mode;
                                          it is not moved between devices here.
            vae_device:                   Device the VAE lives on. Defaults to CPU if not given.
            reconstruct_error_threshold:  Maximum acceptable per-batch MSE between the original
                                          composited RGB images and the VAE round-trip
                                          reconstructions. Raises ``ValueError`` immediately if
                                          any batch exceeds this value, catching misconfigured
                                          VAEs or preprocessing bugs early.
        """
        save_dir = config.save_dir
        save_dir.mkdir(parents=True, exist_ok=True)

        rng = torch.Generator(device="cpu").manual_seed(config.seed)
        stroke_cls = config.stroke_cls

        logger.info(f"Generating {config.length} '{config.stroke_name}' stroke parameters...")
        strokes, images = _generate_strokes_and_images(
            stroke_cls=stroke_cls,
            num=config.length,
            image_size=config.image_size,
            rng=rng,
        )
        logger.info(f"Generated {len(strokes)} strokes and rendered {len(images)} images.")

        # params: (N, num_params, 4), always saved as CPU tensor
        param_tensor = stroke_cls.batch_to_tensor(strokes)
        num_params = len(stroke_cls._field_annotations)
        assert param_tensor.shape == (config.length, num_params, 4), (
            f"Unexpected params shape: {param_tensor.shape}"
        )

        # images: (N, H, W, 4) uint8
        images_np = np.stack([np.array(img) for img in images])
        expected_shape = (config.length, config.image_size, config.image_size, IMAGE_CHANNELS)
        assert images_np.shape == expected_shape, (
            f"Expected images shape {expected_shape}, got {images_np.shape}"
        )
        assert images_np.dtype == np.uint8

        config.save(save_dir / cls.CONFIG_FILE)
        torch.save(param_tensor, save_dir / cls.PARAMS_FILE)
        np.savez_compressed(save_dir / cls.IMAGES_FILE, images=images_np)
        logger.info(f"Saved params and images to {save_dir}")

        if vae is not None:
            device = vae_device or torch.device("cpu")
            logger.info(f"Encoding {config.length} images to VAE latents on {device}...")
            latents_np = _encode_images_to_latents(
                images_np,
                vae,
                device,
                reconstruct_error_threshold=reconstruct_error_threshold,
            )
            np.savez_compressed(save_dir / cls.LATENTS_FILE, latents=latents_np)
            logger.info(
                f"Latents saved to {save_dir / cls.LATENTS_FILE} "
                f"(shape: {latents_np.shape})"
            )

        logger.info(f"Dataset saved to {save_dir}")

    def __init__(
        self,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
        device: torch.device = None,
        mode: "StrokeDatasetMode" = "images",
    ):
        """Load a stroke dataset into memory.

        Args:
            config: Dataset configuration.
            logger: Logger for informational messages.
            device: Device to load tensors onto (default: CPU).
            mode: Which arrays to load and return from ``__getitem__``:
                  "images"  → load only images,  returns (params, image)
                  "latents" → load only latents, returns (params, latent)
                  "all"     → load both,          returns (params, image, latent)
                  "latents" and "all" raise ``FileNotFoundError`` when latents.npz
                  is absent.
        """
        self.config = config
        self.mode = mode
        self.device = device if device is not None else torch.device("cpu")

        stroke_cls = config.stroke_cls
        num_params = len(stroke_cls._field_annotations)

        # params: (N, num_params, 4) — always loaded
        self.stroke_param_tensors: torch.Tensor = torch.load(
            config.save_dir / self.PARAMS_FILE,
            map_location=self.device,
            weights_only=True,
        )
        assert self.stroke_param_tensors.shape == (config.length, num_params, 4), (
            f"Expected params shape ({config.length}, {num_params}, 4), "
            f"got {self.stroke_param_tensors.shape}"
        )

        # images: (N, H, W, 4) uint8 → (N, 4, H, W) float [0, 1]
        if mode in ("images", "all"):
            images_np = np.load(config.save_dir / self.IMAGES_FILE)["images"]
            expected_shape = (config.length, config.image_size, config.image_size, IMAGE_CHANNELS)
            assert images_np.shape == expected_shape, (
                f"Expected images shape {expected_shape}, got {images_np.shape}"
            )
            assert images_np.dtype == np.uint8
            self.image_tensors: torch.Tensor | None = (
                torch.from_numpy(images_np).permute(0, 3, 1, 2).to(self.device).float() / 255.0
            )
        else:
            self.image_tensors = None

        # latents: (N, 4, H//8, W//8) float32
        if mode in ("latents", "all"):
            latents_path = config.save_dir / self.LATENTS_FILE
            if not latents_path.exists():
                raise FileNotFoundError(
                    f"Dataset mode='{mode}' requires latents.npz but it was not found at "
                    f"{latents_path}. Re-run create_stroke_dataset.py to generate latents."
                )
            latents_np = np.load(latents_path)["latents"]
            self.latent_tensors: torch.Tensor | None = torch.from_numpy(latents_np).to(self.device)
        else:
            self.latent_tensors = None

        parts = [f"params: {self.stroke_param_tensors.shape}"]
        if self.image_tensors is not None:
            parts.append(f"images: {self.image_tensors.shape}")
        if self.latent_tensors is not None:
            parts.append(f"latents: {self.latent_tensors.shape}")
        logger.info(f"Dataset loaded [{mode}]: {config.length} samples ({', '.join(parts)})")

    @property
    def num_params(self) -> int:
        return self.stroke_param_tensors.shape[1]

    @property
    def has_latents(self) -> bool:
        return self.latent_tensors is not None

    def __len__(self) -> int:
        return self.config.length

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
        # mode == "all"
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
