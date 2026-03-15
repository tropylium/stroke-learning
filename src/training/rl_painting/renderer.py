"""Stroke renderers for the RL painting environment.

NeuralRenderer: wraps a pretrained StrokeCNN, differentiable (used at training time).
ClassicalRenderer: wraps the drawsvg stroke pipeline, non-differentiable (used at inference).

Both share the same interface:
    __call__(params: Tensor[B, param_dim]) -> Tensor[B, 4, H, W]  # RGBA float [0, 1]

The composite() helper alpha-blends an RGBA stroke onto an RGB canvas.
"""

import torch
import torch.nn as nn

from src.strokes.stroke import Stroke
from src.strokes.utils import pil_to_tensor, stroke_to_pil


def composite(canvas: torch.Tensor, stroke_rgba: torch.Tensor) -> torch.Tensor:
    """Alpha-blend a stroke onto a canvas.

    Args:
        canvas: (B, 3, H, W) float [0, 1]
        stroke_rgba: (B, 4, H, W) float [0, 1], channel order RGBA

    Returns:
        (B, 3, H, W) float [0, 1]
    """
    rgb = stroke_rgba[:, :3]
    alpha = stroke_rgba[:, 3:4]
    return canvas * (1 - alpha) + rgb * alpha


def apply_strokes(
    action: torch.Tensor,
    canvas: torch.Tensor,
    renderer,
    strokes_per_step: int,
    param_dim: int,
) -> torch.Tensor:
    """Apply strokes_per_step strokes from action onto canvas.

    Args:
        action: (B, strokes_per_step * param_dim) float [0, 1]
        canvas: (B, 3, H, W) float [0, 1]
        renderer: NeuralRenderer or ClassicalRenderer
        strokes_per_step: number of strokes per action
        param_dim: dimensionality of a single stroke's parameters

    Returns:
        (B, 3, H, W) updated canvas
    """
    for i in range(strokes_per_step):
        params = action[:, i * param_dim : (i + 1) * param_dim]
        canvas = composite(canvas, renderer(params))
    return canvas


class NeuralRenderer:
    """Differentiable renderer wrapping a pretrained StrokeCNN.

    The model is called as-is; gradients flow through it during training.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def __call__(self, params: torch.Tensor) -> torch.Tensor:
        """
        Args:
            params: (B, param_dim) float [0, 1]

        Returns:
            (B, 4, H, W) float [0, 1] RGBA
        """
        return self.model(params)


class ClassicalRenderer:
    """Non-differentiable renderer using the drawsvg stroke pipeline.

    Loops over the batch on CPU. Intended for inference / visualization only.
    """

    def __init__(self, stroke: Stroke, canvas_size: int) -> None:
        self.stroke = stroke
        self.canvas_size = canvas_size

    def __call__(self, params: torch.Tensor) -> torch.Tensor:
        """
        Args:
            params: (B, param_dim) float [0, 1], on any device

        Returns:
            (B, 4, H, W) float [0, 1] RGBA, on same device as params
        """
        device = params.device
        params_cpu = params.detach().cpu()
        images = []
        for i in range(params_cpu.shape[0]):
            p = self.stroke.single_tensor_to_param(params_cpu[i])
            pil = stroke_to_pil(self.stroke, p, self.canvas_size)
            images.append(pil_to_tensor(pil, image_type="RGBA"))
        return torch.stack(images).to(device)
