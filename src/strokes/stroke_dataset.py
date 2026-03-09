import logging
from pathlib import Path

import drawsvg
import numpy as np
import torch
import yaml
from omegaconf import DictConfig
from PIL import Image
from pydantic import BaseModel
from torch.utils.data import Dataset

from src.training.utils import get_image_channels

from .registry import get_stroke, to_config_dict
from .stroke import Stroke, StrokeParams
from .utils import drawsvg_to_pil


class StrokeDatasetConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    save_dir: Path
    stroke: Stroke
    length: int
    seed: int
    image_size: int
    image_type: str

    @classmethod
    def load(cls, config_path: Path) -> "StrokeDatasetConfig":
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
            config["save_dir"] = Path(config["save_dir"])
            config["stroke"] = get_stroke(DictConfig(config["stroke"]))

        return cls(**config)

    def to_dict(self) -> dict:
        """Return a plain serializable dict (suitable for OmegaConf / YAML)."""
        d = self.model_dump()
        d["save_dir"] = str(self.save_dir)
        d["stroke"] = to_config_dict(self.stroke)
        return d

    def save(self, config_path: Path) -> None:
        with open(config_path, "w") as f:
            yaml.dump(self.to_dict(), f)


class StrokeDataset(Dataset):
    """
    Dataset of stroke parameters and their rendered images for a specific stroke.

    All data is stored in memory for fast access. Dataset is also persisted to disk
    for reproducibility and to avoid re-generation across runs.

    Directory structure:
        save_dir/
        ├── config.yaml       # Dataset configuration
        ├── params.pt         # All stroke parameters (N, param_dim)
        └── images.npz        # All images as numpy array (for storage efficiency)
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
        """
        Load a stroke dataset from a directory.

        Args:
            dir: Directory containing the dataset
            logger: Logger for informational messages
            device: Device to store tensors on. If None, uses CPU. For GPU training,
                    pass the target device to avoid CPU→GPU transfer overhead during training.
            input_config: Optional input config to compare with the loaded config.
        """
        config = StrokeDatasetConfig.load(save_dir / cls.CONFIG_FILE)
        if input_config is not None and config != input_config:
            raise ValueError(
                f"Input config does not match loaded config: {input_config} != {config}"
            )
        return cls(config, logger, device)

    @classmethod
    def generate_and_save(
        cls,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
    ):
        """
        Generate a new stroke dataset and save it to disk.

        Args:
            config: StrokeDatasetConfig with all dataset parameters
            logger: Logger for informational messages
        """
        # setup
        save_dir = config.save_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        rng = torch.Generator(device="cpu").manual_seed(config.seed)

        # create new dataset
        params, images = generate_params_image_pairs(
            config.stroke,
            config.length,
            config.image_size,
            rng,
            config.image_type,
        )
        # Convert to tensors on target device
        # Note: Always save to disk as CPU tensors for portability
        param_tensor_cpu = config.stroke.params_to_tensor(params)

        # save dataset to disk for persistence (always as CPU tensors)
        config.save(save_dir / cls.CONFIG_FILE)

        # Save all params as single file
        torch.save(param_tensor_cpu, save_dir / cls.PARAMS_FILE)

        # Convert PIL images to numpy array
        images_np = np.stack([np.array(img) for img in images])
        expected_shape = (
            len(images),
            config.image_size,
            config.image_size,
            get_image_channels(config.image_type),
        )
        assert (
            images_np.shape == expected_shape
        ), f"Expected images shape {expected_shape}, got {images_np.shape}"
        assert images_np.dtype == np.uint8

        # Save all images as numpy array
        np.savez_compressed(save_dir / cls.IMAGES_FILE, images=images_np)

        logger.info(f"Dataset saved to {save_dir}")

    def __init__(
        self,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
        device: torch.device = None,
    ):
        """
        Create a dataset of stroke parameters and their rendered images.

        Args:
            config: StrokeDatasetConfig with all dataset parameters
            logger: Logger for informational messages
            device: Device to store tensors on. If None, uses CPU. For GPU training,
                    pass the target device to avoid CPU→GPU transfer overhead during training.
        """
        self.config = config
        self.device = device if device is not None else torch.device("cpu")

        # Load all params from single file
        self.stroke_param_tensors: torch.Tensor = torch.load(
            self.config.save_dir / self.PARAMS_FILE,
            map_location=self.device,  # Load directly to target device
            weights_only=True,
        )
        assert self.stroke_param_tensors.shape == (
            self.config.length,
            self.config.stroke.param_dim(),
        ), (
            f"Expected params shape ({self.config.length}, {self.config.stroke.param_dim()}), "
            f"got {self.stroke_param_tensors.shape}"
        )

        expected_channels = get_image_channels(self.config.image_type)
        expected_shape_np = (
            self.config.length,
            self.config.image_size,
            self.config.image_size,
            expected_channels,
        )

        # Load ALL images into memory
        images_np = np.load(self.config.save_dir / self.IMAGES_FILE)["images"]
        assert (
            images_np.shape == expected_shape_np
        ), f"Expected images shape {expected_shape_np}, got {images_np.shape}"
        assert images_np.dtype == np.uint8

        image_tensors = torch.from_numpy(images_np).permute(0, 3, 1, 2).to(self.device)
        self.image_tensors = image_tensors.float() / 255.0

        logger.info(
            f"Dataset loaded: {self.config.length} samples in memory "
            f"(params: {self.stroke_param_tensors.shape}, images: {self.image_tensors.shape})"
        )

    def __len__(self):
        return self.config.length

    def __getitem__(self, index):
        # Everything is in memory - just return directly!
        return self.stroke_param_tensors[index], self.image_tensors[index]


def generate_params_image_pairs(
    stroke: Stroke,
    num_examples: int,
    canvas_size: int,
    rng: torch.Generator,
    image_type: str = "RGBA",
) -> tuple[list[StrokeParams], list[Image.Image]]:
    """Generate a list of stroke parameters and their rendered images of a specific stroke.

    Args:
        stroke: Stroke instance (with config already set)
        num_examples: Number of examples to generate
        canvas_size: Size of canvas for rendering
        rng: PyTorch random generator
        image_type: Either "RGB" (3 channels) or "RGBA" (4 channels)

    Returns:
        tuple: (params, images)
            - params: List of stroke parameter tensors
            - images: List of PIL images (in RGB or RGBA mode)
    """
    # Generate stroke parameters
    params = stroke.generate(num_examples, rng)

    # Render images
    images = []
    for p in params:
        drawing = drawsvg.Drawing(canvas_size, canvas_size)
        stroke.draw(drawing, p, rng)
        img = drawsvg_to_pil(drawing)
        # Convert to desired format (RGB or RGBA)
        img = img.convert(image_type)
        images.append(img)

    return params, images
