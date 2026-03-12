from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import to_rgb_hex


class SimpleGradientConfig(StrokeConfig):
    """Configuration for simple gradient stroke generation."""
    
    name: Literal["simple_gradient"] = "simple_gradient"
    direction: Literal["horizontal", "vertical"] = "horizontal"


@dataclass
class SimpleGradientParams(StrokeParams):
    """
    A simple gradient stroke with position and color.
    """
    color_start: tuple[float, float, float]
    color_end: tuple[float, float, float]

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"SimpleGradientParams(\n"
            f"  color_start=({self.color_start[0]:.2f}, {self.color_start[1]:.2f}, {self.color_start[2]:.2f}),\n"
            f"  color_end=({self.color_end[0]:.2f}, {self.color_end[1]:.2f}, {self.color_end[2]:.2f})\n"
            f")"
        )


class SimpleGradient(Stroke[SimpleGradientConfig, SimpleGradientParams]):
    """Generator that specifically produces SimpleGradientParams instances."""

    ConfigClass = SimpleGradientConfig
    ParamsClass = SimpleGradientParams

    @override
    def param_dim(self) -> int:
        return 6  # 3 (color_start) + 3 (color_end)

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[SimpleGradientParams]:
        result = torch.rand(N, 6, generator=rng)

        return [
            SimpleGradientParams(
                tuple(result[i, 0:3].tolist()),
                tuple(result[i, 3:6].tolist()),
            )
            for i in range(N)
        ]

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: SimpleGradientParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        canvas_size = drawing.width  # assumes height is the same

        gradient = drawsvg.LinearGradient(
            id="gradient",
            x1=0,
            y1=0,
            x2=canvas_size if self.config.direction == "horizontal" else 0,
            y2=0 if self.config.direction == "horizontal" else canvas_size,
        )
        gradient.add_stop(0, to_rgb_hex(param.color_start))
        gradient.add_stop(1.0, to_rgb_hex(param.color_end))
        drawing.append(drawsvg.Rectangle(
            x=0,
            y=0,
            width=canvas_size,
            height=canvas_size,
            fill=gradient,
        ))

        return drawing

    @override
    def single_param_to_tensor(self, param: SimpleGradientParams) -> torch.Tensor:
        return torch.tensor(
            [*param.color_start, *param.color_end]
        )

    @override
    def single_tensor_to_param(self, tensor: torch.Tensor) -> SimpleGradientParams:
        return SimpleGradientParams(
            color_start=tuple(tensor[0:3].tolist()),
            color_end=tuple(tensor[3:6].tolist()),
        )
