from dataclasses import dataclass
from typing import Literal, override

import drawsvg
import torch

from .stroke import Stroke, StrokeConfig, StrokeParams
from .utils import flatten_list, to_rgb_hex


class TriangleConfig(StrokeConfig):
    name: Literal["triangle"] = "triangle"


@dataclass
class TriangleParams(StrokeParams):
    vertex1: tuple[float, float]
    vertex2: tuple[float, float]
    vertex3: tuple[float, float]
    color: tuple[float, float, float]

    def __str__(self) -> str:
        return (
            f"TriangleParams(\n"
            f"  vertex1=({self.vertex1[0]:.2f}, {self.vertex1[1]:.2f}),\n"
            f"  vertex2=({self.vertex2[0]:.2f}, {self.vertex2[1]:.2f}),\n"
            f"  vertex3=({self.vertex3[0]:.2f}, {self.vertex3[1]:.2f}),\n"
            f"  color=({self.color[0]:.2f}, {self.color[1]:.2f}, {self.color[2]:.2f})\n"
            f")"
        )


class Triangle(Stroke[TriangleConfig, TriangleParams]):
    ConfigClass = TriangleConfig
    ParamsClass = TriangleParams

    @override
    def param_dim(self) -> int:
        return 9

    @override
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[TriangleParams]:
        result = torch.rand(N, self.param_dim(), generator=rng)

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
            fill=to_rgb_hex(param.color),
            close="true",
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
                    list(param.color),
                ]
            )
        )

    @override
    def single_tensor_to_param(self, tensor: torch.Tensor) -> TriangleParams:
        return TriangleParams(
            vertex1=tuple(tensor[0:2].tolist()),
            vertex2=tuple(tensor[2:4].tolist()),
            vertex3=tuple(tensor[4:6].tolist()),
            color=tuple(tensor[6:9].tolist()),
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
