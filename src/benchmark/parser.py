"""Parse LLM responses and render stroke outputs."""

import re

import numpy as np
import torch
from PIL import Image

from src.strokes.stroke import Stroke


def parse_stroke_params(response: str, param_dim: int) -> tuple[torch.Tensor | None, str]:
    """
    Parse LLM response to extract stroke parameters.
    
    Expected format: "0.2 0.3 0.5, 0.0 1.0 0.01"
    Each stroke separated by comma, parameters within stroke separated by space.
    
    Args:
        response: LLM response string
        param_dim: Expected number of parameters per stroke
        
    Returns:
        Tuple of (parsed_params, error_message)
        - parsed_params: Tensor of shape (num_strokes, param_dim) or None if parse failed
        - error_message: Empty string if success, error description if failed
    """
    try:
        # Clean up response - find the line with parameters
        cleaned = response.strip()
        
        # Strategy: Look for lines that are mostly numbers, dots, spaces, and commas
        # Split into lines and find the one that best matches our expected format
        lines = cleaned.split('\n')
        
        best_line = None
        best_score = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Count characters that match our expected format
            valid_chars = sum(1 for c in line if c in '0123456789., ')
            # Score is ratio of valid chars to total chars
            if len(line) > 0:
                score = valid_chars / len(line)
                # Bonus for having commas (multiple strokes)
                if ',' in line:
                    score += 0.1
                # Bonus for being long (likely the parameter line)
                if len(line) > 50:
                    score += 0.1
                
                if score > best_score:
                    best_score = score
                    best_line = line
        
        if best_line is None or best_score < 0.8:
            return None, f"Could not find valid parameter line in response"
        
        param_str = best_line.strip()
        
        # Split by comma to get individual strokes
        stroke_strs = [s.strip() for s in param_str.split(',') if s.strip()]
        
        if not stroke_strs:
            return None, "No strokes found after splitting by comma"
        
        parsed_strokes = []
        for i, stroke_str in enumerate(stroke_strs):
            # Split by whitespace to get parameters
            param_strs = stroke_str.split()
            
            if len(param_strs) != param_dim:
                return None, f"Stroke {i+1}: Expected {param_dim} parameters, got {len(param_strs)}"
            
            try:
                params = [float(p) for p in param_strs]
            except ValueError as e:
                return None, f"Stroke {i+1}: Could not parse parameters as floats: {e}"
            
            # Clip values to [0, 1] range
            params = [max(0.0, min(1.0, p)) for p in params]
            parsed_strokes.append(params)
        
        # Convert to tensor
        params_tensor = torch.tensor(parsed_strokes, dtype=torch.float32)
        
        return params_tensor, ""
        
    except Exception as e:
        return None, f"Unexpected error during parsing: {str(e)}"


def render_parsed_strokes(
    params: torch.Tensor, 
    stroke: Stroke, 
    canvas_size: int,
    device: str = "cpu"
) -> Image.Image:
    """
    Render strokes from parsed parameters onto a canvas.
    
    Args:
        params: Parsed parameters with shape (num_strokes, param_dim)
        stroke: Stroke instance to use for rendering
        canvas_size: Size of the canvas (height and width)
        device: Device to use for torch operations
        
    Returns:
        PIL Image of the rendered result
    """
    torch.set_default_device(device)
    
    num_strokes = params.shape[0]
    
    # Initialize blank canvas
    canvas = torch.zeros(1, 3, canvas_size, canvas_size, device=device)
    
    # Render each stroke and composite
    for i in range(num_strokes):
        # Get single stroke params (need to add batch dimension)
        stroke_params = params[i:i+1]  # shape: (1, param_dim)
        
        # Render this stroke
        stroke_img = stroke.draw(stroke_params, canvas_size, debug=False)  # (1, 3, H, W)
        
        # Create mask where stroke has any non-zero values
        # Shape: (1, 1, H, W) - True where any channel is non-zero
        mask = (stroke_img.sum(dim=1, keepdim=True) > 0)
        
        # Overwrite canvas where stroke is non-zero (paint over)
        canvas = torch.where(mask, stroke_img, canvas)
    
    # Convert to PIL
    canvas_np = canvas[0].cpu().numpy().transpose(1, 2, 0)  # (H, W, 3)
    canvas_np = (canvas_np * 255).astype(np.uint8)
    return Image.fromarray(canvas_np)

