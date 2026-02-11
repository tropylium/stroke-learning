"""Generate and visualize stroke examples for LLM learning."""

import numpy as np
import torch
from PIL import Image

from src.strokes.stroke import Stroke
from src.strokes.utils import stroke_to_pil


def generate_examples(
    stroke: Stroke,
    num_examples: int,
    canvas_size: int,
    rng: torch.Generator,
):
    """
    Generate random stroke examples with parameters and rendered outputs.

    Args:
        stroke: Stroke instance to generate examples
        num_examples: Number of examples to generate
        canvas_size: Size of the canvas (height and width)
        rng: Random number generator for reproducibility

    Returns:
        List of (params_instance, rendered_image_pil) tuples
    """
    # Generate random stroke parameters
    params = stroke.generate(num_examples, rng=rng)

    # Render each stroke parameter
    examples = []
    for p in params:
        img_pil = stroke_to_pil(stroke, p, canvas_size)
        examples.append((p, img_pil))

    return examples


def format_params(stroke: Stroke, params) -> str:
    """
    Format stroke parameters as space-separated string with 2 decimal places, no leading zeros.

    Args:
        stroke: Stroke instance for tensor conversion
        params: StrokeParams instance

    Returns:
        Formatted string like ".20 .35 .50"
    """
    tensor = stroke.params_to_tensor([params])[0]
    formatted = []
    for p in tensor:
        val = f"{p.item():.2f}"
        # Remove leading zero
        if val.startswith("0."):
            val = val[1:]
        elif val.startswith("-0."):
            val = "-" + val[2:]
        formatted.append(val)
    return " ".join(formatted)


def format_examples_as_text(examples: list, stroke: Stroke = None) -> str:
    """
    Format examples as text for LLM consumption (comma-separated, no leading zeros).

    Args:
        examples: List of (params_instance, rendered_image_pil) tuples
        stroke: Stroke instance for tensor conversion (if None, will be extracted from first example)

    Returns:
        Formatted text string with all example parameters, comma-separated
    """
    param_strings = []
    for params, _ in examples:
        # Get stroke from the params if not provided
        if stroke is None:
            # This assumes we have access to stroke - in practice it's passed from caller
            raise ValueError("stroke parameter is required")
        param_str = format_params(stroke, params)
        param_strings.append(param_str)
    return ", ".join(param_strings)


def create_example_grid(examples: list, canvas_size: int) -> Image.Image:
    """
    Create a grid image showing only rendered outputs (no text).

    Args:
        examples: List of (params_instance, rendered_image_pil) tuples
        canvas_size: Size of rendered images

    Returns:
        PIL Image showing grid of rendered examples
    """
    num_examples = len(examples)

    # Calculate grid dimensions (try to make roughly square)
    cols = int(np.ceil(np.sqrt(num_examples)))
    rows = int(np.ceil(num_examples / cols))

    padding = 10

    # Create blank canvas
    grid_width = cols * canvas_size + (cols + 1) * padding
    grid_height = rows * canvas_size + (rows + 1) * padding
    grid = Image.new("RGB", (grid_width, grid_height), color="white")

    # Paste each example
    for i, (params, img) in enumerate(examples):
        row = i // cols
        col = i % cols

        x_pos = padding + col * (canvas_size + padding)
        y_pos = padding + row * (canvas_size + padding)

        grid.paste(img, (x_pos, y_pos))

    return grid
