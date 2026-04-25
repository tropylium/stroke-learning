import drawsvg

from ..stroke import Color, Length, LengthGen, Position, PositionCentralBias, Stroke, register
from ..stroke import LengthTriangular


@register("circle")
class Circle(Stroke):
    center: Position
    center_gen = PositionCentralBias(bias=2.0)
    fill_color: Color
    radius: Length
    radius_gen = LengthTriangular(lo=0.1, mode=0.15, hi=0.3)

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        cx, cy = self.center.scale(drawing.width)
        r = self.radius.scale(drawing.width)
        drawing.append(drawsvg.Circle(
            cx=cx,
            cy=cy,
            r=r,
            fill=self.fill_color.to_rgb_hex(),
            fill_opacity=1,
        ))
        return drawing
