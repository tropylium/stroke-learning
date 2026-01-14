import io

import drawsvg
import torch
from PIL import Image

from .stroke import Stroke
from .utils import format_float_list


def drawsvg_to_pil(drawing: drawsvg.Drawing) -> Image.Image:
    buff = io.BytesIO()
    drawing.save_png(buff)
    return Image.open(buff)


class Rectangle(Stroke):
    """
    Draws a rectangle with position, size (width and height), and color.

    The position is the center of the rectangle.
    The size is the width and height of the rectangle.
    The color is the color of the rectangle (RGB values).
    """

    def __init__(self):
        super().__init__()

    @property
    def param_dim(self) -> int:
        return 7  # 2 (position) + 2 (size) + 3 (color)

    def generate_params(
        self, batch_size: int, rng: torch.Generator = None
    ) -> torch.Tensor:
        result = torch.rand(batch_size, self.param_dim, generator=rng)
        size = result[:, 2:4]
        # make small rectangles more likely
        # make zero size rectangles impossible
        result[:, 2:4] = 0.01 + 0.99 * torch.exp(4 * size) / torch.exp(torch.tensor(4))
        return result

    def draw(
        self, params: torch.Tensor, canvas_size: int, debug: bool = False
    ) -> list[Image.Image]:
        images = []
        for param in params:
            center = param[:2]
            width = param[2]
            height = param[3]
            color = param[4:]

            # Convert center-based to top-left corner
            x = canvas_size * (center[0] - width / 2)
            y = canvas_size * (center[1] - height / 2)

            d = drawsvg.Drawing(canvas_size, canvas_size)
            rect = drawsvg.Rectangle(
                x=x,
                y=y,
                width=canvas_size * width,
                height=canvas_size * height,
                fill=f"rgb({int(256*color[0])}, {int(256*color[1])}, {int(256*color[2])})",
                fill_opacity=1,
            )
            d.append(rect)
            image = drawsvg_to_pil(d)
            images.append(image)  # type: ignore
        return images

    def params_to_str(self, params: torch.Tensor) -> list[str]:
        result = []
        for i in range(params.shape[0]):
            center = format_float_list(params[i, :2])
            width = format_float_list(params[i, 2:3])
            height = format_float_list(params[i, 3:4])
            color = format_float_list(params[i, 4:7])
            result.append(
                "\n".join(
                    [
                        f"Rectangle(",
                        f"    center={center},",
                        f"    width={width},",
                        f"    height={height},",
                        f"    color={color}",
                        f")",
                    ]
                )
            )
        return result
