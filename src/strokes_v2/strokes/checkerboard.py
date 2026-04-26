import drawsvg

from ..stroke import (
    Angle,
    Color,
    Length,
    LengthTriangular,
    Position,
    Special,
    PositionCentralBias,
    Stroke,
    register,
)
from pydantic import BaseModel


@register("checkerboard")
class Checkerboard(Stroke):
    color_ul: Color
    color_br: Color
    center: Position
    center_gen = PositionCentralBias(bias=2.0)
    width: Length
    width_gen = LengthTriangular(lo=0.2, mode=0.3, hi=0.6)

    class Config(BaseModel):
        squares_per_side: int = 4

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        canvas_size = drawing.width
        cx, cy = self.center.scale(drawing.width)
        w = self.width.scale(drawing.width)

        w = self.width.scale(drawing.width)
        drawing.append(drawsvg.Rectangle(
            x=cx - w / 2,
            y=cy - w / 2,
            width=w,
            height=w,
            fill=self.color_br.to_rgb_hex(),
            fill_opacity=1,
        ))


        small_w = w / self.config.squares_per_side
        for i in range(self.config.squares_per_side):
            for j in range(self.config.squares_per_side):
                if (i + j) % 2 == 0:
                    drawing.append(drawsvg.Rectangle(
                        x=cx - w / 2 + i * small_w,
                        y=cy - w / 2 + j * small_w,
                        width=small_w,
                        height=small_w,
                        fill=self.color_ul.to_rgb_hex(),
                        fill_opacity=1,
                    ))

        return drawing
