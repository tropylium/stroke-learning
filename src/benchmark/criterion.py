"""Evaluation criteria for comparing target and rendered images."""

import numpy as np
from PIL import Image


def crop_to_square(image: Image.Image) -> Image.Image:
    """
    Center-crop an image to make it square.

    Args:
        image: PIL Image to crop

    Returns:
        Square PIL Image (cropped from center)
    """
    width, height = image.size
    size = min(width, height)

    # Calculate center crop coordinates
    left = (width - size) // 2
    top = (height - size) // 2
    right = left + size
    bottom = top + size

    return image.crop((left, top, right, bottom))


def compute_mse(target: Image.Image, rendered: Image.Image) -> float:
    """
    Compute Mean Squared Error between target and rendered images.

    This metric is resolution-independent: the target is resized to match
    the rendered image dimensions before comparison.

    Args:
        target: Target PIL Image to match
        rendered: Rendered PIL Image from LLM output

    Returns:
        MSE value in range [0, 1], where 0 = perfect match, 1 = maximum difference
    """
    # Resize target to match rendered dimensions (resolution-independent)
    if target.size != rendered.size:
        target_resized = target.resize(rendered.size, Image.Resampling.LANCZOS)
    else:
        target_resized = target

    # Convert to numpy arrays and normalize to [0, 1]
    target_np = np.array(target_resized).astype(float) / 255.0
    rendered_np = np.array(rendered).astype(float) / 255.0

    # Compute MSE
    mse = np.mean((target_np - rendered_np) ** 2)

    return float(mse)
