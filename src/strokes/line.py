from dataclasses import dataclass
from typing import override

import drawsvg
import torch

from .stroke import StrokeGenerator, StrokeParams
from .utils import to_rgb_hex


@dataclass
class LineParams(StrokeParams):
    start_point: tuple[float, float]
    end_point: tuple[float, float]
    stroke_color: tuple[float, float, float]
    stroke_width: float

    @override
    @classmethod
    def param_dim(cls) -> int:
        return 8

    @override
    def draw(
        self, d: drawsvg.Drawing, rng: torch.Generator | None = None
    ) -> drawsvg.Drawing:
        canvas_size = d.width  # assumes height is the same
        line = drawsvg.Line(
            sx=canvas_size * self.start_point[0],
            sy=canvas_size * self.start_point[1],
            ex=canvas_size * self.end_point[0],
            ey=canvas_size * self.end_point[1],
            stroke=to_rgb_hex(self.stroke_color),
            stroke_width=canvas_size * self.stroke_width,
        )
        d.append(line)
        return d

    @override
    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([*self.start_point, *self.end_point, *self.stroke_color, self.stroke_width])

    @override
    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "LineParams":
        return LineParams(
            tuple(tensor[0:2].tolist()),
            tuple(tensor[2:4].tolist()),
            tuple(tensor[4:7].tolist()),
            tensor[7].item(),
        )

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"LineStroke(\n"
            f"  start_point=({self.start_point[0]:.2f}, {self.start_point[1]:.2f}),\n"
            f"  end_point=({self.end_point[0]:.2f}, {self.end_point[1]:.2f}),\n"
            f"  stroke_color=({self.stroke_color[0]:.2f}, {self.stroke_color[1]:.2f}, {self.stroke_color[2]:.2f}),\n"
            f"  stroke_width={self.stroke_width:.2f}\n"
            f")"
        )


@dataclass
class LineGenerator(StrokeGenerator[LineParams]):

    def __init__(self):
        pass

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[LineParams]:
        result = torch.rand(N, 8, generator=rng)

        stroke_width = result[:, 7]
        # make small lines more likely
        # make zero size lines impossible
        stroke_width = 0.01 + 0.99 * torch.exp(5 * stroke_width) / torch.exp(torch.tensor(5))
        return [
            LineParams(
                start_point=tuple(result[i, 0:2].tolist()),
                end_point=tuple(result[i, 2:4].tolist()),
                stroke_color=tuple(result[i, 4:7].tolist()),
                stroke_width=stroke_width[i].item(),
            )
            for i in range(N)
        ]