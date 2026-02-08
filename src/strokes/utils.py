import io

import drawsvg
import torch
from PIL import Image


def format_float_list(values: torch.Tensor) -> list[str]:
    return [f"{value:.2f}" for value in values.tolist()]


def drawsvg_to_pil(drawing: drawsvg.Drawing) -> Image.Image:
    buff = io.BytesIO()
    drawing.save_png(buff)
    return Image.open(buff)
