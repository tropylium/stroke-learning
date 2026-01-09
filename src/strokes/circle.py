import torch

from .stroke import Stroke
from .utils import anti_alias, draw_debug_points, format_float_list


class Circle(Stroke):
    """
    Draws a circle with position, radius, and color.
    """
    def __init__(self):
        super().__init__()

    @property
    def param_dim(self) -> int:
        return 6 # 2 (position) + 1 (radius) + 3 (color)

    def generate_params(
        self, batch_size: int, rng: torch.Generator = None
    ) -> torch.Tensor:
        result = torch.rand(batch_size, self.param_dim, generator=rng)
        radii = result[:, 2:3]
        # make small circles more likely
        # make zero size circles impossible
        result[:, 2:3] = 0.01 + 0.99 * torch.exp(5 * radii) / torch.exp(torch.tensor(5))
        return result

    def draw(
        self, params: torch.Tensor, canvas_size: int, debug: bool = False
    ) -> torch.Tensor:
        batch_size = params.shape[0]
        center = params[:, :2]  # shape: (batch_size, 2)
        radius = params[:, 2:3]  # shape: (batch_size, 1)
        color = params[:, 3:6]   # shape: (batch_size, 3)

        # Create coordinate grid (avoid flattening for better memory efficiency)
        y, x = torch.meshgrid(
            torch.linspace(0, 1, canvas_size, device=params.device),
            torch.linspace(0, 1, canvas_size, device=params.device),
            indexing='ij'
        )
        # Shape: (1, canvas_size, canvas_size) for broadcasting
        x = x.unsqueeze(0)
        y = y.unsqueeze(0)

        # Compute distance from center for each pixel
        # Broadcasting: (batch, 1, 1) with (1, H, W) -> (batch, H, W)
        distance = torch.sqrt(
            (x - center[:, 0:1, None])**2 + 
            (y - center[:, 1:2, None])**2
        )

        # Create mask where distance <= radius
        mask = (distance <= radius.unsqueeze(-1))  # shape: (batch, H, W)

        # Initialize empty canvas and fill with color where mask is True
        canvas = torch.zeros(batch_size, 3, canvas_size, canvas_size, device=params.device)
        # Broadcast color (batch, 3, 1, 1) with mask (batch, 1, H, W)
        canvas = color[:, :, None, None] * mask[:, None, :, :]

        if debug:
            draw_debug_points(canvas, center)

            horiz_radius_offset = torch.cat([radius, torch.zeros_like(radius)], dim=1)
            vert_radius_offset = torch.cat([torch.zeros_like(radius), radius], dim=1)
            draw_debug_points(canvas, center + horiz_radius_offset)
            draw_debug_points(canvas, center - horiz_radius_offset)
            draw_debug_points(canvas, center + vert_radius_offset)
            draw_debug_points(canvas, center - vert_radius_offset)

        # Apply anti-aliasing
        canvas = anti_alias(canvas)

        return canvas

    def params_to_str(self, params: torch.Tensor) -> list[str]:
        result = []
        for i in range(params.shape[0]):
            center = format_float_list(params[i, :2])
            radius = format_float_list(params[i, 2:3])
            color = format_float_list(params[i, 3:6])
            result.append(
                "\n".join(
                    [
                        f"Circle(",
                        f"    center={center},",
                        f"    radius={radius},",
                        f"    color={color}",
                        f")",
                    ]
                )
            )
        return result
