import io

import drawsvg
import torch
from PIL import Image

from .stroke import Stroke
from .utils import anti_alias, draw_debug_points, format_float_list


def drawsvg_to_pil(drawing: drawsvg.Drawing) -> Image.Image:
    buff = io.BytesIO()
    drawing.save_png(buff)
    return Image.open(buff)


class Circle(Stroke):
    """
    Draws a circle with position, radius, and color.
    """
    def __init__(self):
        super().__init__()

    @property
    def param_dim(self) -> int:
        return 6 # 2 (position) + 1 (radius) + 3 (color)

    def generate_params(
        self, batch_size: int, rng: torch.Generator = None
    ) -> torch.Tensor:
        result = torch.rand(batch_size, self.param_dim, generator=rng)
        radii = result[:, 2:3]
        # make small circles more likely
        # make zero size circles impossible
        result[:, 2:3] = 0.01 + 0.99 * torch.exp(5 * radii) / torch.exp(torch.tensor(5))
        return result

    def draw(
        self, params: torch.Tensor, canvas_size: int, debug: bool = False
    ) -> torch.Tensor:
        images = []
        for param in params:
            center = param[:2]
            radius = param[2]
            color = param[3:]
            d = drawsvg.Drawing(canvas_size, canvas_size)
            circle = drawsvg.Circle(
                cx=canvas_size * center[0],
                cy=canvas_size * center[1],
                r=canvas_size * radius,
                fill=f"rgb({int(256*color[0])}, {int(256*color[1])}, {int(256*color[2])})",
                fill_opacity=1,
            )
            d.append(circle)
            image = drawsvg_to_pil(d)
            images.append(image)  # type: ignore
        return images

    def params_to_str(self, params: torch.Tensor) -> list[str]:
        result = []
        for i in range(params.shape[0]):
            center = format_float_list(params[i, :2])
            radius = format_float_list(params[i, 2:3])
            color = format_float_list(params[i, 3:6])
            result.append(
                "\n".join(
                    [
                        f"Circle(",
                        f"    center={center},",
                        f"    radius={radius},",
                        f"    color={color}",
                        f")",
                    ]
                )
            )
        return result
