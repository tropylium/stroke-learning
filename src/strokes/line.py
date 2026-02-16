from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import to_rgb_hex


class LineConfig(StrokeConfig):
    name: Literal["line"] = "line"
    break_symmetry: Literal["none", "left", "right"] = (
        "none"  # have the start point always on the left or right (eliminate multiple representations of the same line), or do not break symmetry
    )


@dataclass
class LineParams(StrokeParams):
    start_point: tuple[float, float]
    end_point: tuple[float, float]
    stroke_color: tuple[float, float, float]
    stroke_width: float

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


class Line(Stroke[LineConfig, LineParams]):

    ConfigClass = LineConfig
    ParamsClass = LineParams

    @override
    def param_dim(self) -> int:
        return 8

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[LineParams]:
        result = torch.rand(N, 8, generator=rng)

        if self.config.break_symmetry != "none":
            start_point_x = result[:, 0]
            end_point_x = result[:, 2]

            if self.config.break_symmetry == "left":
                swap_indices = start_point_x < end_point_x
                # swap start and end points if start is to the right of end
                result[swap_indices, :2], result[swap_indices, 2:4] = (
                    result[swap_indices, 2:4],
                    result[swap_indices, :2],
                )
            elif self.config.break_symmetry == "right":
                swap_indices = start_point_x > end_point_x
                # swap start and end points if start is to the left of end
                result[swap_indices, :2], result[swap_indices, 2:4] = (
                    result[swap_indices, 2:4],
                    result[swap_indices, :2],
                )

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

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: LineParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        canvas_size = drawing.width  # assumes height is the same
        line = drawsvg.Line(
            sx=canvas_size * param.start_point[0],
            sy=canvas_size * param.start_point[1],
            ex=canvas_size * param.end_point[0],
            ey=canvas_size * param.end_point[1],
            stroke=to_rgb_hex(param.stroke_color),
            stroke_width=canvas_size * param.stroke_width,
        )
        drawing.append(line)
        return drawing

    @override
    def params_to_tensor(self, params: list[LineParams]) -> torch.Tensor:
        return torch.stack(
            [
                torch.tensor(
                    [*p.start_point, *p.end_point, *p.stroke_color, p.stroke_width]
                )
                for p in params
            ]
        )

    @override
    def tensor_to_params(self, tensor: torch.Tensor) -> list[LineParams]:
        return [
            LineParams(
                start_point=tuple(tensor[i, 0:2].tolist()),
                end_point=tuple(tensor[i, 2:4].tolist()),
                stroke_color=tuple(tensor[i, 4:7].tolist()),
                stroke_width=tensor[i, 7].item(),
            )
            for i in range(tensor.shape[0])
        ]
