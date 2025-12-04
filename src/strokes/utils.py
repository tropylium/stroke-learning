import torch
from torchvision.transforms.functional import gaussian_blur


def anti_alias(canvas: torch.Tensor) -> torch.Tensor:
    """
    Apply a slight blur to the canvas, which simulates anti-aliasing.
    The canvas should have shape (batch_size, channels, height, width) in accordance with the PyTorch convention.
    """
    # Use torchvision's native gaussian blur with kernel_size=3 and sigma=0.5
    return gaussian_blur(canvas, kernel_size=3, sigma=0.5)
