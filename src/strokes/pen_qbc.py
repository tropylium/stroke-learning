from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import to_rgb_hex


class PenQBCConfig(StrokeConfig):
    """Configuration for QBC stroke generation."""
    name: Literal["pen_qbc"] = "pen_qbc"
    approx_res: int = 100 # number of points to approximate the QBC with
    color: list[float, float, float] = [1, 1, 1] # white
    


@dataclass
class PenQBCParams(StrokeParams):
    """
    A QBC stroke with position and color.
    """
    p0: tuple[float, float] # position of the first point of the QBC
    p1: tuple[float, float] # position of the second point of the QBC
    p2: tuple[float, float] # position of the third point of the QBC
    
    stroke_width: float # stroke_width of the QBC
    

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"QBCParams(\n"
            f"  p0=({self.p0[0]:.2f}, {self.p0[1]:.2f}),\n"
            f"  p1=({self.p1[0]:.2f}, {self.p1[1]:.2f}),\n"
            f"  p2=({self.p2[0]:.2f}, {self.p2[1]:.2f}),\n"
            f"  stroke_width={self.stroke_width:.2f},\n"
            f")"
        )


class PenQBC(Stroke[PenQBCConfig, PenQBCParams]):
    """Generator that specifically produces PenQBCParams instances."""

    ConfigClass = PenQBCConfig
    ParamsClass = PenQBCParams

    @override
    def param_dim(self) -> int:
        return 7  # 3 (points) + 1 (stroke_width)

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[PenQBCParams]:
        result = torch.rand(N, self.param_dim(), generator=rng)
        stroke_widths = result[:, 6:7]
        stroke_widths = 0.01 + 0.99 * torch.exp(5 * stroke_widths) / torch.exp(torch.tensor(5))

        return [
            PenQBCParams(
                p0=tuple(result[i, 0:2].tolist()),
                p1=tuple(result[i, 2:4].tolist()),
                p2=tuple(result[i, 4:6].tolist()),
                stroke_width=stroke_widths[i].item(),
            )
            for i in range(N)
        ]

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: PenQBCParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        canvas_size = drawing.width  # assumes height is the same

        transformed_param = PenQBCParams(
            p0=(canvas_size * param.p0[0], canvas_size * param.p0[1]),
            p1=(canvas_size * param.p1[0], canvas_size * param.p1[1]),
            p2=(canvas_size * param.p2[0], canvas_size * param.p2[1]),
            stroke_width=canvas_size * param.stroke_width,
        )

        for i in range(self.config.approx_res):
            t = i / self.config.approx_res
            x = (1 - t) * (1 - t) * transformed_param.p0[0] + 2 * t * (1 - t) * transformed_param.p1[0] + t * t * transformed_param.p2[0]
            y = (1 - t) * (1 - t) * transformed_param.p0[1] + 2 * t * (1 - t) * transformed_param.p1[1] + t * t * transformed_param.p2[1]
            drawing.append(drawsvg.Circle(
                cx=x,
                cy=y,
                r=transformed_param.stroke_width / 2,
                fill=to_rgb_hex(self.config.color),
                fill_opacity=1,
            ))

        return drawing

    @override
    def single_param_to_tensor(self, param: PenQBCParams) -> torch.Tensor:
        return torch.tensor(
            [*param.p0, *param.p1, *param.p2, param.stroke_width]
        )

    @override
    def single_tensor_to_param(self, tensor: torch.Tensor) -> PenQBCParams:
        return PenQBCParams(
            p0=tuple(tensor[0:2].tolist()),
            p1=tuple(tensor[2:4].tolist()),
            p2=tuple(tensor[4:6].tolist()),
            stroke_width=tensor[6].item(),
        )
