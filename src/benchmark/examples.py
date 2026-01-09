"""Generate and visualize stroke examples for LLM learning."""

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.strokes.stroke import Stroke


def generate_examples(
    stroke: Stroke,
    num_examples: int,
    canvas_size: int,
    device: str = "cpu",
    seed: int = 0,
):
    """
    Generate random stroke examples with parameters and rendered outputs.

    Args:
        stroke: Stroke instance to generate examples for
        num_examples: Number of examples to generate
        canvas_size: Size of the canvas (height and width)
        device: Device to use for torch operations
        seed: Random seed for reproducible parameter generation

    Returns:
        List of (params_tensor, rendered_image_pil) tuples
    """
    # Set default device
    torch.set_default_device(device)

    # Create RNG for reproducible parameter generation
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    # Generate random parameters
    params = stroke.generate_params(num_examples, rng=rng)

    # Draw all examples at once
    rendered = stroke.draw(params, canvas_size, debug=False)

    # Convert to PIL images
    examples = []
    for i in range(num_examples):
        # Get single example params and image
        param = params[i]
        img_tensor = rendered[i]  # shape: (3, H, W)

        # Convert to numpy and PIL
        img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)
        img_np = (img_np * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_np)

        examples.append((param, img_pil))

    return examples


def format_params(params: torch.Tensor) -> str:
    """
    Format parameters as space-separated string with 2 decimal places, no leading zeros.
    
    Args:
        params: Parameter tensor of shape (param_dim,)
        
    Returns:
        Formatted string like ".20 .35 .50"
    """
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
        examples: List of (params_tensor, rendered_image_pil) tuples
        
    Returns:
        Formatted text string with all example parameters, comma-separated
    """
    param_strings = []
    for params, _ in examples:
        param_str = format_params(params)
        param_strings.append(param_str)
    return ", ".join(param_strings)


def create_example_grid(examples: list, stroke: Stroke, canvas_size: int) -> Image.Image:
    """
    Create a grid image showing only rendered outputs (no text).
    
    Args:
        examples: List of (params_tensor, rendered_image_pil) tuples
        stroke: Stroke instance (for metadata)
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
    grid = Image.new('RGB', (grid_width, grid_height), color='white')
    
    # Paste each example
    for i, (params, img) in enumerate(examples):
        row = i // cols
        col = i % cols
        
        x_pos = padding + col * (canvas_size + padding)
        y_pos = padding + row * (canvas_size + padding)
        
        grid.paste(img, (x_pos, y_pos))
    
    return grid
