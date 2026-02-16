from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import to_rgb_hex


class RectangleConfig(StrokeConfig):
    """Configuration for rectangle stroke generation."""
    
    name: Literal["rectangle"] = "rectangle"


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

    def __str__(self) -> str:
        """Format stroke with rounded floats and line breaks."""
        return (
            f"RectangleParams(\n"
            f"  center=({self.center_x:.2f}, {self.center_y:.2f}),\n"
            f"  size=({self.width:.2f}, {self.height:.2f}),\n"
            f"  color=({self.color[0]:.2f}, {self.color[1]:.2f}, {self.color[2]:.2f})\n"
            f")"
        )


class Rectangle(Stroke[RectangleConfig, RectangleParams]):
    """Generator that specifically produces RectangleParams instances."""

    ConfigClass = RectangleConfig
    ParamsClass = RectangleParams

    @override
    def param_dim(self) -> int:
        return 7  # 2 (position) + 2 (size) + 3 (color)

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

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: RectangleParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        canvas_size = drawing.width  # assumes height is the same

        # Convert center-based to top-left corner
        x = canvas_size * (param.center_x - param.width / 2)
        y = canvas_size * (param.center_y - param.height / 2)

        rect = drawsvg.Rectangle(
            x=x,
            y=y,
            width=canvas_size * param.width,
            height=canvas_size * param.height,
            fill=to_rgb_hex(param.color),
            fill_opacity=1,
        )
        drawing.append(rect)
        return drawing

    @override
    def params_to_tensor(self, params: list[RectangleParams]) -> torch.Tensor:
        return torch.stack(
            [
                torch.tensor([p.center_x, p.center_y, p.width, p.height, *p.color])
                for p in params
            ]
        )

    @override
    def tensor_to_params(self, tensor: torch.Tensor) -> list[RectangleParams]:
        return [
            RectangleParams(
                tensor[i, 0].item(),
                tensor[i, 1].item(),
                tensor[i, 2].item(),
                tensor[i, 3].item(),
                tuple(tensor[i, 4:7].tolist()),
            )
            for i in range(tensor.shape[0])
        ]
