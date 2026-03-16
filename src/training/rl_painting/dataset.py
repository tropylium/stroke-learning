"""MNIST dataset loading for the RL painting environment."""

from pathlib import Path

import torch
import torchvision.transforms.v2 as T
from torchvision.datasets import MNIST


def load_mnist(
    split: str,
    canvas_size: int,
    data_dir: str | Path = "data/mnist",
) -> torch.Tensor:
    """Load MNIST as a flat tensor of RGB images at the target canvas size.

    Downloads to data_dir if not already present. Images are resized from
    28x28 grayscale to (canvas_size x canvas_size) and expanded to 3 channels.

    Args:
        split: "train" or "test"
        canvas_size: spatial size of output images
        data_dir: directory to download / cache MNIST

    Returns:
        Float tensor of shape (N, 3, canvas_size, canvas_size) in [0, 1] on CPU
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    transform = T.Compose(
        [
            T.Resize((canvas_size, canvas_size), antialias=True),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
        ]
    )

    dataset = MNIST(
        root=str(data_dir),
        train=(split == "train"),
        download=True,
        transform=transform,
    )

    # Stack all images into a single tensor (N, 1, H, W) then expand to RGB
    images = torch.stack([dataset[i][0] for i in range(len(dataset))])  # (N, 1, H, W)
    images = images.expand(-1, 3, -1, -1).contiguous()                  # (N, 3, H, W)
    return images
