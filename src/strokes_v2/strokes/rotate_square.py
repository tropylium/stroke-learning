import drawsvg

from ..stroke import (Angle, Color, Length, LengthGen, LengthTriangular, Position, PositionCentralBias, Stroke,
                      register)


@register("rotate_square")
class RotateSquare(Stroke):
    center: Position
    center_gen = PositionCentralBias(bias=2.0)
    size: Length
    size_gen = LengthTriangular(lo=0.2, mode=0.3, hi=0.6)
    rotation: Angle
    color: Color

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        x, y = self.center.scale(drawing.width)
        size = self.size.scale(drawing.width)
        drawing.append(drawsvg.Rectangle(
            x=x - size / 2,
            y=y - size / 2,
            width=size,
            height=size,
            fill=self.color.to_rgb_hex(),
            transform=f"rotate({self.rotation.degrees()}, {x}, {y})",
        ))
        return drawing