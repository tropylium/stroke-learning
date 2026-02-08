from dataclasses import dataclass
from typing import override

import drawsvg
import torch

from .stroke import StrokeGenerator, StrokeParams


@dataclass
class CircleParams(StrokeParams):
    center_x: float
    center_y: float
    radius: float
    color: tuple[float, float, float]

    @override
    @classmethod
    def param_dim(cls) -> int:
        return 6

    @override
    def draw(
        self, d: drawsvg.Drawing, rng: torch.Generator | None = None
    ) -> drawsvg.Drawing:
        canvas_size = d.width  # assumes height is the same
        circle = drawsvg.Circle(
            cx=canvas_size * self.center_x,
            cy=canvas_size * self.center_y,
            r=canvas_size * self.radius,
            fill=f"rgb({int(256*self.color[0])}, {int(256*self.color[1])}, {int(256*self.color[2])})",
            fill_opacity=1,
        )
        d.append(circle)
        return d

    @override
    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([self.center_x, self.center_y, self.radius, *self.color])

    @override
    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "CircleParams":
        return CircleParams(
            tensor[0].item(),
            tensor[1].item(),
            tensor[2].item(),
            tuple(tensor[3:6].tolist()),
        )

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"CircleStroke(\n"
            f"  center=({self.center_x:.2f}, {self.center_y:.2f}),\n"
            f"  radius={self.radius:.2f},\n"
            f"  color=({self.color[0]:.2f}, {self.color[1]:.2f}, {self.color[2]:.2f})\n"
            f")"
        )


@dataclass
class CircleGenerator(StrokeGenerator[CircleParams]):

    def __init__(self):
        pass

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
