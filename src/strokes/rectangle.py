from dataclasses import dataclass
from typing import override

import drawsvg
import torch

from .stroke import StrokeGenerator, StrokeParams


@dataclass
class RectangleParams(StrokeParams):
    """
    A rectangle stroke with center position, size (width and height), and color.
    """

    center_x: float
    center_y: float
    width: float
    height: float
    color: tuple[float, float, float]

    @override
    @classmethod
    def param_dim(cls) -> int:
        return 7  # 2 (position) + 2 (size) + 3 (color)

    @override
    def draw(
        self, d: drawsvg.Drawing, rng: torch.Generator | None = None
    ) -> drawsvg.Drawing:
        canvas_size = d.width  # assumes height is the same

        # Convert center-based to top-left corner
        x = canvas_size * (self.center_x - self.width / 2)
        y = canvas_size * (self.center_y - self.height / 2)

        rect = drawsvg.Rectangle(
            x=x,
            y=y,
            width=canvas_size * self.width,
            height=canvas_size * self.height,
            fill=f"rgb({int(256*self.color[0])}, {int(256*self.color[1])}, {int(256*self.color[2])})",
            fill_opacity=1,
        )
        d.append(rect)
        return d

    @override
    def to_tensor(self) -> torch.Tensor:
        return torch.tensor(
            [self.center_x, self.center_y, self.width, self.height, *self.color]
        )

    @override
    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "RectangleParams":
        return RectangleParams(
            tensor[0].item(),
            tensor[1].item(),
            tensor[2].item(),
            tensor[3].item(),
            tuple(tensor[4:7].tolist()),
        )

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"RectangleParams(\n"
            f"  center=({self.center_x:.2f}, {self.center_y:.2f}),\n"
            f"  size=({self.width:.2f}, {self.height:.2f}),\n"
            f"  color=({self.color[0]:.2f}, {self.color[1]:.2f}, {self.color[2]:.2f})\n"
            f")"
        )


@dataclass
class RectangleGenerator(StrokeGenerator[RectangleParams]):
    """Generator that specifically produces RectangleParams instances."""

    def __init__(self):
        pass

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[RectangleParams]:
        result = torch.rand(N, 7, generator=rng)
        size = result[:, 2:4]
        # make small rectangles more likely
        # make zero size rectangles impossible
        size = 0.01 + 0.99 * torch.exp(4 * size) / torch.exp(torch.tensor(4))

        return [
            RectangleParams(
                result[i, 0].item(),
                result[i, 1].item(),
                size[i, 0].item(),
                size[i, 1].item(),
                tuple(result[i, 4:7].tolist()),
            )
            for i in range(N)
        ]
