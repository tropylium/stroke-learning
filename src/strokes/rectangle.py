import torch

from .stroke import Stroke
from .utils import anti_alias, draw_debug_points, format_float_list


class Rectangle(Stroke):
    """
    Draws a rectangle with position, size (width and height), and color.

    The position is the center of the rectangle.
    The size is the width and height of the rectangle.
    The color is the color of the rectangle (RGB values).
    """

    def __init__(self):
        super().__init__()

    @property
    def param_dim(self) -> int:
        return 7  # 2 (position) + 2 (size) + 3 (color)

    def generate_params(
        self, batch_size: int, rng: torch.Generator = None
    ) -> torch.Tensor:
        result = torch.rand(batch_size, self.param_dim, generator=rng)
        size = result[:, 2:4]
        # make small rectangles more likely
        # make zero size rectangles impossible
        result[:, 2:4] = 0.01 + 0.99 * torch.exp(4 * size) / torch.exp(torch.tensor(4))
        return result

    def draw(
        self, params: torch.Tensor, canvas_size: int, debug: bool = False
    ) -> torch.Tensor:
        batch_size = params.shape[0]
        center = params[:, :2]  # shape: (batch_size, 2)
        width = params[:, 2:3]  # shape: (batch_size, 1)
        height = params[:, 3:4]  # shape: (batch_size, 1)
        color = params[:, 4:7]  # shape: (batch_size, 3)

        # Create coordinate grid (avoid flattening for better memory efficiency)
        y, x = torch.meshgrid(
            torch.linspace(0, 1, canvas_size, device=params.device),
            torch.linspace(0, 1, canvas_size, device=params.device),
            indexing="ij",
        )
        # Shape: (1, canvas_size, canvas_size) for broadcasting
        x = x.unsqueeze(0)
        y = y.unsqueeze(0)

        # Compute distance from center for each pixel
        # Broadcasting: (batch, 1, 1) with (1, H, W) -> (batch, H, W)
        mask = (torch.abs(x - center[:, 0:1, None]) <= width[:, :, None] / 2) & (
            torch.abs(y - center[:, 1:2, None]) <= height[:, :, None] / 2
        )  # shape: (batch, H, W)

        # Broadcast color (batch, 3, 1, 1) with mask (batch, 1, H, W)
        canvas = color[:, :, None, None] * mask[:, None, :, :]

        if debug:
            # draw center point and corners
            draw_debug_points(canvas, center)

            half_width = torch.cat([width, torch.zeros_like(width)], dim=1) / 2
            half_height = torch.cat([torch.zeros_like(height), height], dim=1) / 2
            draw_debug_points(canvas, center + half_width)
            draw_debug_points(canvas, center - half_width)
            draw_debug_points(canvas, center + half_height)
            draw_debug_points(canvas, center - half_height)

        # Apply anti-aliasing
        canvas = anti_alias(canvas)

        return canvas

    def params_to_str(self, params: torch.Tensor) -> list[str]:
        result = []
        for i in range(params.shape[0]):
            center = format_float_list(params[i, :2])
            width = format_float_list(params[i, 2:3])
            height = format_float_list(params[i, 3:4])
            color = format_float_list(params[i, 4:7])
            result.append(
                "\n".join(
                    [
                        f"Rectangle(",
                        f"    center={center},",
                        f"    width={width},",
                        f"    height={height},",
                        f"    color={color}",
                        f")",
                    ]
                )
            )
        return result
