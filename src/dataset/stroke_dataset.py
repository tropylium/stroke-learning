import logging
from pathlib import Path

import torch
import yaml
from omegaconf import DictConfig
from PIL import Image
from pydantic import BaseModel
from torch.utils.data import Dataset

from src.strokes import Stroke, get_stroke, pil_to_tensor, to_config_dict
from src.training.utils import get_image_channels

from .utils import generate_params_image_pairs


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
        └── images/           # All images as PNGs (for storage efficiency)
            ├── 00000000.png
            └── ...
    """
    CONFIG_FILE = "config.yaml"
    PARAMS_FILE = "params.pt"
    IMAGES_DIR = "images"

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

        # Create images directory and save each image as PNG (compressed)
        images_dir = save_dir / cls.IMAGES_DIR
        images_dir.mkdir(exist_ok=True)

        logger.info(f"Saving {len(params)} images to disk...")
        for i in range(len(params)):
            image_path = images_dir / f"{i:08d}.png"
            images[i].save(image_path)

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
        self.stroke_param_tensors = torch.load(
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

        # Load ALL images into memory
        images_dir = self.config.save_dir / self.IMAGES_DIR
        logger.info(f"Loading {self.config.length} images into memory...")
        image_tensors = []
        for i in range(self.config.length):
            image_path = images_dir / f"{i:08d}.png"
            with Image.open(image_path) as img:
                image = img.convert(self.config.image_type).copy()
            image_tensors.append(pil_to_tensor(image, self.config.image_type))
        # Stack on CPU first, then move to target device
        self.image_tensors = torch.stack(image_tensors).to(self.device)

        expected_channels = get_image_channels(self.config.image_type)
        assert self.image_tensors.shape == (
            self.config.length,
            expected_channels,
            self.config.image_size,
            self.config.image_size,
        ), (
            f"Expected images shape ({self.config.length}, {expected_channels}, "
            f"{self.config.image_size}, {self.config.image_size}), "
            f"got {self.image_tensors.shape}"
        )

        logger.info(
            f"Dataset loaded: {self.config.length} samples in memory "
            f"(params: {self.stroke_param_tensors.shape}, images: {self.image_tensors.shape})"
        )

    def __len__(self):
        return self.config.length

    def __getitem__(self, index):
        # Everything is in memory - just return directly!
        return self.stroke_param_tensors[index], self.image_tensors[index]
