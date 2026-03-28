from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import to_rgb_hex


class QBCConfig(StrokeConfig):
    """Configuration for QBC stroke generation."""
    name: Literal["qbc"] = "qbc"
    approx_res: int = 100 # number of points to approximate the QBC with
    


@dataclass
class QBCParams(StrokeParams):
    """
    A QBC stroke with position and color.
    """
    p0: tuple[float, float] # position of the first point of the QBC
    p1: tuple[float, float] # position of the second point of the QBC
    p2: tuple[float, float] # position of the third point of the QBC
    
    stroke_width_start: float # starting stroke_width of the QBC
    stroke_width_end: float # ending stroke_width of the QBC
    color: tuple[float, float, float] # color of the QBC
    

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"QBCParams(\n"
            f"  p0=({self.p0[0]:.2f}, {self.p0[1]:.2f}),\n"
            f"  p1=({self.p1[0]:.2f}, {self.p1[1]:.2f}),\n"
            f"  p2=({self.p2[0]:.2f}, {self.p2[1]:.2f}),\n"
            f"  stroke_width_start={self.stroke_width_start:.2f},\n"
            f"  stroke_width_end={self.stroke_width_end:.2f},\n"
            f"  color=({self.color[0]:.2f}, {self.color[1]:.2f}, {self.color[2]:.2f})\n"
            f")"
        )


class QBC(Stroke[QBCConfig, QBCParams]):
    """Generator that specifically produces QBCParams instances."""

    ConfigClass = QBCConfig
    ParamsClass = QBCParams

    @override
    def param_dim(self) -> int:
        return 11  # 6 (points) + 2 (radius) + 3 (color)

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[QBCParams]:
        result = torch.rand(N, self.param_dim(), generator=rng)
        stroke_widths = result[:, 6:8]
        stroke_widths = 0.01 + 0.99 * torch.exp(5 * stroke_widths) / torch.exp(torch.tensor(5))

        return [
            QBCParams(
                p0=tuple(result[i, 0:2].tolist()),
                p1=tuple(result[i, 2:4].tolist()),
                p2=tuple(result[i, 4:6].tolist()),
                stroke_width_start=stroke_widths[i, 0].item(),
                stroke_width_end=stroke_widths[i, 1].item(),
                color=tuple(result[i, 8:11].tolist()),
            )
            for i in range(N)
        ]

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: QBCParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        canvas_size = drawing.width  # assumes height is the same

        transformed_param = QBCParams(
            p0=(canvas_size * param.p0[0], canvas_size * param.p0[1]),
            p1=(canvas_size * param.p1[0], canvas_size * param.p1[1]),
            p2=(canvas_size * param.p2[0], canvas_size * param.p2[1]),
            stroke_width_start=canvas_size * param.stroke_width_start,
            stroke_width_end=canvas_size * param.stroke_width_end,
            color=tuple(param.color),
        )

        for i in range(self.config.approx_res):
            t = i / self.config.approx_res
            x = (1 - t) * (1 - t) * transformed_param.p0[0] + 2 * t * (1 - t) * transformed_param.p1[0] + t * t * transformed_param.p2[0]
            y = (1 - t) * (1 - t) * transformed_param.p0[1] + 2 * t * (1 - t) * transformed_param.p1[1] + t * t * transformed_param.p2[1]
            stroke_width = (1 - t) * transformed_param.stroke_width_start + t * transformed_param.stroke_width_end
            drawing.append(drawsvg.Circle(
                cx=x,
                cy=y,
                r=stroke_width / 2,
                fill=to_rgb_hex(transformed_param.color),
                fill_opacity=1,
            ))

        return drawing

    @override
    def single_param_to_tensor(self, param: QBCParams) -> torch.Tensor:
        return torch.tensor(
            [*param.p0, *param.p1, *param.p2, param.stroke_width_start, param.stroke_width_end, *param.color]
        )

    @override
    def single_tensor_to_param(self, tensor: torch.Tensor) -> QBCParams:
        return QBCParams(
            p0=tuple(tensor[0:2].tolist()),
            p1=tuple(tensor[2:4].tolist()),
            p2=tuple(tensor[4:6].tolist()),
            stroke_width_start=tensor[6].item(),
            stroke_width_end=tensor[7].item(),
            color=tuple(tensor[8:11].tolist()),
        )
