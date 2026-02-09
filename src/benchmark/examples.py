"""Generate and visualize stroke examples for LLM learning."""

import numpy as np
import torch
from PIL import Image

from src.strokes.stroke import StrokeGenerator
from src.strokes.utils import stroke_to_pil


def generate_examples(
    generator: StrokeGenerator,
    num_examples: int,
    canvas_size: int,
    rng: torch.Generator,
):
    """
    Generate random stroke examples with parameters and rendered outputs.

    Args:
        generator: Generator instance to create strokes
        num_examples: Number of examples to generate
        canvas_size: Size of the canvas (height and width)
        rng: Random number generator for reproducibility

    Returns:
        List of (stroke_instance, rendered_image_pil) tuples
    """
    # Generate random stroke instances
    strokes = generator.generate(num_examples, rng=rng)

    # Render each stroke instance
    examples = []
    for stroke in strokes:
        img_pil = stroke_to_pil(stroke, canvas_size)
        examples.append((stroke, img_pil))

    return examples


def format_params(stroke) -> str:
    """
    Format stroke parameters as space-separated string with 2 decimal places, no leading zeros.

    Args:
        stroke: StrokeParams instance

    Returns:
        Formatted string like ".20 .35 .50"
    """
    params = stroke.to_tensor()
    formatted = []
    for p in params:
        val = f"{p.item():.2f}"
        # Remove leading zero
        if val.startswith("0."):
            val = val[1:]
        elif val.startswith("-0."):
            val = "-" + val[2:]
        formatted.append(val)
    return " ".join(formatted)


def format_examples_as_text(examples: list) -> str:
    """
    Format examples as text for LLM consumption (comma-separated, no leading zeros).

    Args:
        examples: List of (stroke_instance, rendered_image_pil) tuples

    Returns:
        Formatted text string with all example parameters, comma-separated
    """
    param_strings = []
    for stroke, _ in examples:
        param_str = format_params(stroke)
        param_strings.append(param_str)
    return ", ".join(param_strings)


def create_example_grid(examples: list, canvas_size: int) -> Image.Image:
    """
    Create a grid image showing only rendered outputs (no text).

    Args:
        examples: List of (stroke_instance, rendered_image_pil) tuples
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
    for i, (stroke, img) in enumerate(examples):
        row = i // cols
        col = i % cols

        x_pos = padding + col * (canvas_size + padding)
        y_pos = padding + row * (canvas_size + padding)

        grid.paste(img, (x_pos, y_pos))

    return grid
