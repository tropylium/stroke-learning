import logging
from pathlib import Path

import drawsvg
import numpy as np
import torch
import yaml
from pydantic import BaseModel
from torch.utils.data import Dataset

from .stroke import Stroke, get_stroke_class
from .utils import drawsvg_to_pil

IMAGE_TYPE = "RGBA"
IMAGE_CHANNELS = 4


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

    @classmethod
    def load_from_dir(
        cls,
        save_dir: Path,
        logger: logging.Logger,
        device: torch.device = None,
        input_config: StrokeDatasetConfig = None,
    ) -> "StrokeDataset":
        """Load a stroke dataset from a directory.

        Args:
            save_dir: Directory containing the saved dataset.
            logger: Logger for informational messages.
            device: Device to load tensors onto (default: CPU).
            input_config: Optional config to validate against the saved one.
        """
        config = StrokeDatasetConfig.load(save_dir / cls.CONFIG_FILE)
        if input_config is not None and config != input_config:
            raise ValueError(
                f"Input config does not match loaded config:\n"
                f"  expected: {input_config}\n"
                f"  loaded:   {config}"
            )
        return cls(config, logger, device)

    @classmethod
    def generate_and_save(
        cls,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
    ) -> None:
        """Generate a new stroke dataset and save it to disk.

        Args:
            config: Dataset configuration.
            logger: Logger for informational messages.
        """
        save_dir = config.save_dir
        save_dir.mkdir(parents=True, exist_ok=True)

        rng = torch.Generator(device="cpu").manual_seed(config.seed)
        stroke_cls = config.stroke_cls

        strokes, images = _generate_strokes_and_images(
            stroke_cls=stroke_cls,
            num=config.length,
            image_size=config.image_size,
            rng=rng,
        )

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

        logger.info(f"Dataset saved to {save_dir}")

    def __init__(
        self,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
        device: torch.device = None,
    ):
        """Load a stroke dataset into memory.

        Args:
            config: Dataset configuration.
            logger: Logger for informational messages.
            device: Device to load tensors onto (default: CPU).
        """
        self.config = config
        self.device = device if device is not None else torch.device("cpu")

        stroke_cls = config.stroke_cls
        num_params = len(stroke_cls._field_annotations)

        # params: (N, num_params, 4)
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
        images_np = np.load(config.save_dir / self.IMAGES_FILE)["images"]
        expected_shape = (config.length, config.image_size, config.image_size, IMAGE_CHANNELS)
        assert images_np.shape == expected_shape, (
            f"Expected images shape {expected_shape}, got {images_np.shape}"
        )
        assert images_np.dtype == np.uint8

        self.image_tensors: torch.Tensor = (
            torch.from_numpy(images_np).permute(0, 3, 1, 2).to(self.device).float() / 255.0
        )

        logger.info(
            f"Dataset loaded: {config.length} samples "
            f"(params: {self.stroke_param_tensors.shape}, "
            f"images: {self.image_tensors.shape})"
        )

    @property
    def num_params(self) -> int:
        return self.stroke_param_tensors.shape[1]

    def __len__(self) -> int:
        return self.config.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (stroke_params, image) for the given index.

        Returns:
            stroke_params: (num_params, 4) — structured parameter tensor
            image:         (4, H, W) float in [0, 1]
        """
        return self.stroke_param_tensors[index], self.image_tensors[index]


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
    for stroke in strokes:
        drawing = drawsvg.Drawing(image_size, image_size)
        stroke.draw(drawing)
        images.append(drawsvg_to_pil(drawing).convert(IMAGE_TYPE))
    return strokes, images
