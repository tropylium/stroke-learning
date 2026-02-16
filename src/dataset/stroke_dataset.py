import logging
from pathlib import Path
from typing import Literal

import torch
import yaml
from omegaconf import DictConfig
from PIL import Image
from pydantic import BaseModel
from torch.utils.data import Dataset

from src.strokes import Stroke, get_stroke, pil_to_tensor, to_config_dict

from .utils import generate_params_image_pairs


class StrokeDatasetConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    name: Literal["stroke"] = "stroke"

    stroke: Stroke
    data_dir: Path
    length: int
    seed: int
    image_size: int
    image_type: str
    recreate: bool = False

    @classmethod
    def load(cls, config_path: Path) -> "StrokeDatasetConfig":
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
            config["stroke"] = get_stroke(DictConfig(config["stroke"]))
            config["data_dir"] = Path(config["data_dir"])

        return cls(**config)

    def save(self, config_path: Path) -> None:
        with open(config_path, "w") as f:
            config = self.model_dump()
            config["stroke"] = to_config_dict(self.stroke)
            config["data_dir"] = str(self.data_dir)
            yaml.dump(config, f)


class StrokeDataset(Dataset):
    """
    Dataset of stroke parameters and their rendered images for a specific stroke.
    
    All data is stored in memory for fast access. Dataset is also persisted to disk
    for reproducibility and to avoid re-generation across runs.
    
    Directory structure:
        data_dir/
        ├── config.yaml       # Dataset configuration
        ├── params.pt         # All stroke parameters (N, param_dim)
        └── images/           # All images as PNGs (for storage efficiency)
            ├── 00000000.png
            └── ...
    """

    def __init__(
        self,
        config: StrokeDatasetConfig,
        logger: logging.Logger,
    ):
        """
        Create a dataset of stroke parameters and their rendered images.

        Args:
            config: StrokeDatasetConfig with all dataset parameters
            
        Note:
            Dataset tensors are always kept on CPU for compatibility with DataLoader workers.
            Move to desired device during training (e.g., in training loop or collate_fn).
        """
        self.config = config
        # Always use CPU for dataset generation/storage to avoid multiprocessing issues
        self.rng = torch.Generator().manual_seed(self.config.seed)

        if self.config.data_dir.exists() and not self.config.recreate:
            logger.info(f"Loading existing dataset from {self.config.data_dir}")
            raw_config = StrokeDatasetConfig.load(
                self.config.data_dir / "config.yaml"
            )
            assert config == raw_config, "Config mismatch"

            # Load all params from single file (cheap - ~1 MB for 10k samples)
            self.stroke_param_tensors = torch.load(
                self.config.data_dir / "params.pt",
                map_location="cpu",
                weights_only=True,
            )

            # Load ALL images into memory
            images_dir = self.config.data_dir / "images"
            logger.info(f"Loading {self.config.length} images into memory...")
            image_tensors = []
            for i in range(self.config.length):
                image_path = images_dir / f"{i:08d}.png"
                with Image.open(image_path) as img:
                    image = img.convert(self.config.image_type).copy()
                image_tensors.append(pil_to_tensor(image, self.config.image_type))
            self.image_tensors = torch.stack(image_tensors)

            logger.info(
                f"Dataset loaded: {self.config.length} samples in memory "
                f"(params: {self.stroke_param_tensors.shape}, images: {self.image_tensors.shape})"
            )
        else:
            logger.info(f"Creating new dataset at {self.config.data_dir}")

            # create new dataset
            self.config.data_dir.mkdir(parents=True, exist_ok=True)
            params, images = generate_params_image_pairs(
                self.config.stroke,
                self.config.length,
                self.config.image_size,
                self.rng,
                self.config.image_type,
            )
            # Convert to CPU tensors and keep in memory
            self.stroke_param_tensors = self.config.stroke.params_to_tensor(params).cpu()
            self.image_tensors = torch.stack(
                [pil_to_tensor(img, self.config.image_type) for img in images]
            ).cpu()

            # save dataset to disk for persistence
            self.config.save(self.config.data_dir / "config.yaml")
            
            # Save all params as single file
            torch.save(self.stroke_param_tensors, self.config.data_dir / "params.pt")
            
            # Create images directory and save each image as PNG (compressed)
            images_dir = self.config.data_dir / "images"
            images_dir.mkdir(exist_ok=True)
            
            logger.info(f"Saving {len(params)} images to disk...")
            for i in range(len(params)):
                image_path = images_dir / f"{i:08d}.png"
                images[i].save(image_path)
            
            logger.info(f"Dataset saved to {self.config.data_dir}")

    def __len__(self):
        return self.config.length

    def __getitem__(self, index):
        # Everything is in memory - just return directly!
        return self.stroke_param_tensors[index], self.image_tensors[index]
