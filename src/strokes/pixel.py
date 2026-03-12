from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import to_rgb_hex


class PixelConfig(StrokeConfig):
    """Configuration for pixel stroke generation."""
    
    name: Literal["pixel"] = "pixel"
    resolution: float # number of pixels per side (so the canvas is resolution^2 pixels)


@dataclass
class PixelParams(StrokeParams):
    """
    A pixel stroke with position and color.
    """

    center_x: float
    center_y: float
    color: tuple[float, float, float]

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"PixelParams(\n"
            f"  center=({self.center_x:.2f}, {self.center_y:.2f}),\n"
            f"  color=({self.color[0]:.2f}, {self.color[1]:.2f}, {self.color[2]:.2f})\n"
            f")"
        )


class Pixel(Stroke[PixelConfig, PixelParams]):
    """Generator that specifically produces PixelParams instances."""

    ConfigClass = PixelConfig
    ParamsClass = PixelParams

    @override
    def param_dim(self) -> int:
        return 5  # 2 (position) + 3 (color)

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[PixelParams]:
        result = torch.rand(N, 5, generator=rng)

        return [
            PixelParams(
                result[i, 0].item(),
                result[i, 1].item(),
                tuple(result[i, 2:5].tolist()),
            )
            for i in range(N)
        ]

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: PixelParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        canvas_size = drawing.width  # assumes height is the same

        pixel_size = canvas_size / self.config.resolution

        # Truncate to top left corner
        x = pixel_size * int(param.center_x * self.config.resolution) 
        y = pixel_size * int(param.center_y * self.config.resolution)

        rect = drawsvg.Rectangle(
            x=x,
            y=y,
            width=pixel_size,
            height=pixel_size,
            fill=to_rgb_hex(param.color),
            fill_opacity=1,
        )
        drawing.append(rect)
        return drawing

    @override
    def single_param_to_tensor(self, param: PixelParams) -> torch.Tensor:
        return torch.tensor(
            [param.center_x, param.center_y, *param.color]
        )

    @override
    def single_tensor_to_param(self, tensor: torch.Tensor) -> PixelParams:
        return PixelParams(
            center_x=tensor[0].item(),
            center_y=tensor[1].item(),
            color=tuple(tensor[2:5].tolist()),
        )
