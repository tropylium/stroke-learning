"""Dataset generation for inverse rendering training."""

import drawsvg
import torch

from src.strokes.dataset import StrokeDataset
from src.strokes.registry import get_stroke
from src.strokes.utils import drawsvg_to_pil


def generate_stroke_dataset(
    stroke_name: str,
    total_size: int,
    canvas_size: int,
    rng: torch.Generator,
    image_type: str = "RGB",
):
    """Generate synthetic stroke dataset.

    Args:
        stroke_name: Name of stroke type (e.g., 'circle', 'rectangle')
        total_size: Total number of samples to generate
        canvas_size: Size of canvas for rendering
        rng: PyTorch random generator
        image_type: Either "RGB" (3 channels) or "RGBA" (4 channels)

    Returns:
        tuple: (params, images, param_dim)
            - params: List of stroke parameters
            - images: List of PIL images (in RGB or RGBA mode)
            - param_dim: Dimension of parameter space
    """
    # Get stroke class and create instance with default config
    stroke_class = get_stroke(stroke_name)
    stroke = stroke_class.default()

    # Generate stroke parameters
    params = stroke.generate(total_size, rng)

    # Render images
    images = []
    for p in params:
        drawing = drawsvg.Drawing(canvas_size, canvas_size)
        stroke.draw(drawing, p, rng)
        img = drawsvg_to_pil(drawing)
        # Convert to desired format (RGB or RGBA)
        img = img.convert(image_type)
        images.append(img)

    return params, images, stroke.param_dim()


def create_train_test_split(
    params,
    images,
    train_size: int,
    batch_size: int,
    image_type: str = "RGB",
    stroke_name: str = None,
):
    """Create train/test dataloaders from parameters and images.

    Args:
        params: List of stroke parameters
        images: List of PIL images
        train_size: Number of samples for training
        batch_size: Batch size for dataloaders
        image_type: Either "RGB" (3 channels) or "RGBA" (4 channels)
        stroke_name: Name of stroke type (needed to get the stroke class for tensor conversion)

    Returns:
        tuple: (train_dataloader, test_dataloader)
    """
    from torch.utils.data import DataLoader

    # Get stroke class for tensor conversion
    stroke_class = get_stroke(stroke_name)
    stroke = stroke_class.default()

    train_set = StrokeDataset(
        params[:train_size], images[:train_size], stroke, image_type=image_type
    )
    test_set = StrokeDataset(
        params[train_size:], images[train_size:], stroke, image_type=image_type
    )

    train_dataloader = DataLoader(train_set, batch_size=batch_size)
    test_dataloader = DataLoader(test_set, batch_size=batch_size)

    return train_dataloader, test_dataloader
