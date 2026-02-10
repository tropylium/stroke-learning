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
    stroke_registry = get_stroke(stroke_name)
    params_class = stroke_registry.Params
    generator = stroke_registry.Generator()

    # Generate stroke parameters
    params = generator.generate(total_size, rng)

    # Render images
    images = []
    for p in params:
        drawing = drawsvg.Drawing(canvas_size, canvas_size)
        p.draw(drawing, rng)
        img = drawsvg_to_pil(drawing)
        # Convert to desired format (RGB or RGBA)
        img = img.convert(image_type)
        images.append(img)

    return params, images, params_class.param_dim()


def create_train_test_split(
    params, images, train_size: int, batch_size: int, image_type: str = "RGB"
):
    """Create train/test dataloaders from parameters and images.

    Args:
        params: List of stroke parameters
        images: List of PIL images
        train_size: Number of samples for training
        batch_size: Batch size for dataloaders
        image_type: Either "RGB" (3 channels) or "RGBA" (4 channels)

    Returns:
        tuple: (train_dataloader, test_dataloader)
    """
    from torch.utils.data import DataLoader

    train_set = StrokeDataset(
        params[:train_size], images[:train_size], image_type=image_type
    )
    test_set = StrokeDataset(
        params[train_size:], images[train_size:], image_type=image_type
    )

    train_dataloader = DataLoader(train_set, batch_size=batch_size)
    test_dataloader = DataLoader(test_set, batch_size=batch_size)

    return train_dataloader, test_dataloader
