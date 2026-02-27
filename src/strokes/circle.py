from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import to_rgb_hex


class CircleConfig(StrokeConfig):
    """Configuration for circle stroke generation."""
    
    name: Literal["circle"] = "circle"


@dataclass
class CircleParams(StrokeParams):
    center_x: float
    center_y: float
    radius: float
    color: tuple[float, float, float]

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"CircleStroke(\n"
            f"  center=({self.center_x:.2f}, {self.center_y:.2f}),\n"
            f"  radius={self.radius:.2f},\n"
            f"  color=({self.color[0]:.2f}, {self.color[1]:.2f}, {self.color[2]:.2f})\n"
            f")"
        )


class Circle(Stroke[CircleConfig, CircleParams]):

    ConfigClass = CircleConfig
    ParamsClass = CircleParams

    @override
    def param_dim(self) -> int:
        return 6

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[CircleParams]:
        result = torch.rand(N, 6, generator=rng)
        radii = result[:, 2:3]
        # make small circles more likely
        # make zero size circles impossible
        radii = 0.01 + 0.99 * torch.exp(5 * radii) / torch.exp(torch.tensor(5))
        return [
            CircleParams(
                result[i, 0].item(),
                result[i, 1].item(),
                radii[i].item(),
                tuple(result[i, 3:6].tolist()),
            )
            for i in range(N)
        ]

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: CircleParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        canvas_size = drawing.width  # assumes height is the same
        circle = drawsvg.Circle(
            cx=canvas_size * param.center_x,
            cy=canvas_size * param.center_y,
            r=canvas_size * param.radius,
            fill=to_rgb_hex(param.color),
            fill_opacity=1,
        )
        drawing.append(circle)
        return drawing

    @override
    def single_param_to_tensor(self, param: CircleParams) -> torch.Tensor:
        return torch.tensor(
            [param.center_x, param.center_y, param.radius, *param.color]
        )

    @override
    def single_tensor_to_param(self, tensor: torch.Tensor) -> CircleParams:
        return CircleParams(
            center_x=tensor[0].item(),
            center_y=tensor[1].item(),
            radius=tensor[2].item(),
            color=tuple(tensor[3:6].tolist()),
        )
