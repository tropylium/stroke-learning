import io

import drawsvg
import torch
from PIL import Image


def format_float_list(values: torch.Tensor) -> list[str]:
    return [f"{value:.2f}" for value in values.tolist()]


def drawsvg_to_pil(drawing: drawsvg.Drawing) -> Image.Image:
    buff = io.BytesIO()
    drawing.save_png(buff)
    buff.seek(0)
    return Image.open(buff)


def stroke_to_pil(stroke, canvas_size: int) -> Image.Image:
    """
    Render a single stroke instance to a PIL Image.

    Args:
        stroke: StrokeParams instance to render
        canvas_size: Size of the canvas (height and width)

    Returns:
        PIL Image of the rendered stroke
    """
    d = drawsvg.Drawing(canvas_size, canvas_size, origin=(0, 0))
    stroke.draw(d)
    return drawsvg_to_pil(d)
