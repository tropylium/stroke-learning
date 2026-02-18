import drawsvg
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.strokes.stroke import Stroke, StrokeParams
from src.strokes.utils import drawsvg_to_pil


def generate_params_image_pairs(stroke: Stroke, num_examples: int, canvas_size: int, rng: torch.Generator, image_type: str = "RGBA") -> tuple[list[StrokeParams], list[Image.Image]]:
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