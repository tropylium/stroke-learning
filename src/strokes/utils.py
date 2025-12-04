import torch
from torchvision.transforms.functional import gaussian_blur


def anti_alias(canvas: torch.Tensor) -> torch.Tensor:
    """
    Apply a slight blur to the canvas, which simulates anti-aliasing.
    The canvas should have shape (batch_size, channels, height, width) in accordance with the PyTorch convention.
    """
    # Use torchvision's native gaussian blur with kernel_size=3 and sigma=0.5
    return gaussian_blur(canvas, kernel_size=3, sigma=0.5)

DEBUG_COLOR = torch.tensor([1.0, 0.3, 1.0])  # roughly magenta


def draw_debug_points(
    canvas: torch.Tensor,
    points: torch.Tensor,
    color: torch.Tensor | None = None,
    radius: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Draw debug points on the canvas in place.
    `canvas`: shape (batch_size, channels, height, width.
    `points`: shape (batch_size, 2).
    `color`: shape (batch_size, 3).
    `radius`: shape (batch_size, 1).
    """
    batch_size, channels, height, width = canvas.shape
    device = canvas.device
    if color is None:
        color = torch.tile(DEBUG_COLOR, (batch_size, 1)).to(device)
    if radius is None:
        radius = torch.full((batch_size, 1, 1), 0.02, device=device)

    yy, xx = torch.meshgrid(
        torch.linspace(0, 1, height, device=device),
        torch.linspace(0, 1, width, device=device),
        indexing="ij",
    )
    xx = xx.unsqueeze(0)
    yy = yy.unsqueeze(0)

    distance = torch.sqrt(
        (xx - points[:, 0:1, None]) ** 2 + (yy - points[:, 1:2, None]) ** 2
    )

    mask = distance <= radius

    points_canvas = color[:, :, None, None] * mask[:, None, :, :]
    canvas[points_canvas > 0] = points_canvas[points_canvas > 0]
    return canvas


def format_float_list(values: torch.Tensor) -> list[str]:
    return [f"{value:.2f}" for value in values.tolist()]
