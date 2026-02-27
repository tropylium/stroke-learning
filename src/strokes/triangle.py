from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import flatten_list, to_rgb_hex


class TriangleConfig(StrokeConfig):
    name: Literal["triangle"] = "triangle"
    colors: Literal["all", "stroke only", "fill only"] = "all"


@dataclass
class TriangleParams(StrokeParams):
    vertex1: tuple[float, float]
    vertex2: tuple[float, float]
    vertex3: tuple[float, float]
    stroke_width: float | None
    stroke_color: tuple[float, float, float] | None
    fill_color: tuple[float, float, float] | None

    def __str__(self) -> str:
        return f"TriangleParams(vertex1={self.vertex1}, vertex2={self.vertex2}, vertex3={self.vertex3}, stroke_width={self.stroke_width}, stroke_color={self.stroke_color}, fill_color={self.fill_color})"


class Triangle(Stroke[TriangleConfig, TriangleParams]):
    ConfigClass = TriangleConfig
    ParamsClass = TriangleParams

    @override
    def param_dim(self) -> int:
        stroke_dim = 4 if self.config.colors in ["stroke only", "all"] else 0
        fill_dim = 3 if self.config.colors in ["fill only", "all"] else 0
        return 6 + stroke_dim + fill_dim

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[TriangleParams]:
        result = torch.rand(N, self.param_dim(), generator=rng)

        if self.config.colors != "fill only":
            stroke_width = result[:, 6:7]
            # make small strokes more likely
            # make zero width strokes impossible
            stroke_width = 0.01 + 0.99 * torch.exp(4 * stroke_width) / torch.exp(torch.tensor(5))
            result[:, 6:7] = stroke_width
        
        return self.tensor_to_params(result)

    @override
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: TriangleParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        canvas_size = drawing.width
        transformed_vertices = [
            canvas_size * coord for coord in flatten_list([param.vertex1, param.vertex2, param.vertex3])
        ]
        triangle = drawsvg.Lines(
            *transformed_vertices,
            stroke=to_rgb_hex(param.stroke_color) if param.stroke_color is not None else None,
            fill=to_rgb_hex(param.fill_color) if param.fill_color is not None else None,
            close="true",
            stroke_width=canvas_size * param.stroke_width if param.stroke_width is not None else 0,
            stroke_linejoin='round',
        )
        drawing.append(triangle)
        return drawing

    @override
    def single_param_to_tensor(self, param: TriangleParams) -> torch.Tensor:
        return torch.tensor(
            flatten_list(
                [
                    list(param.vertex1),
                    list(param.vertex2),
                    list(param.vertex3),
                    [param.stroke_width] if param.stroke_width is not None else [],
                    list(param.stroke_color) if param.stroke_color is not None else [],
                    list(param.fill_color) if param.fill_color is not None else [],
                ]
            )
        )

    @override
    def single_tensor_to_param(self, tensor: torch.Tensor) -> TriangleParams:
        match self.config.colors:
            case "stroke only":
                stroke_width = tensor[6:7].item()
                stroke_color = tuple(tensor[7:10].tolist())
                fill_color = None
            case "fill only":
                stroke_width = None
                stroke_color = None
                fill_color = tuple(tensor[6:9].tolist())
            case "all":
                stroke_width = tensor[6:7].item()
                stroke_color = tuple(tensor[7:10].tolist())
                fill_color = tuple(tensor[10:13].tolist())
            
        return TriangleParams(
            vertex1=tuple(tensor[0:2].tolist()),
            vertex2=tuple(tensor[2:4].tolist()),
            vertex3=tuple(tensor[4:6].tolist()),
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            fill_color=fill_color,
        )

    @override
    def canonical_representation(self, params: torch.Tensor) -> torch.Tensor:
        # triangle vertices can be permuted in 6 ways
        # we sort them by x coordinate
        vertices = params[:, 0:6].reshape(-1, 3, 2)  # (N, 3, 2)
        rest = params[:, 6:]                          # (N, color_dim)

        # argsort by x; gradients flow through gather, not argsort
        sort_idx = torch.argsort(vertices[:, :, 0], dim=1)          # (N, 3)
        sort_idx_expanded = sort_idx.unsqueeze(-1).expand(-1, -1, 2) # (N, 3, 2)
        sorted_vertices = torch.gather(vertices, 1, sort_idx_expanded)

        return torch.cat([sorted_vertices.reshape(-1, 6), rest], dim=1)