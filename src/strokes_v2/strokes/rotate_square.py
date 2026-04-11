import drawsvg

from ..stroke import (Angle, Color, Length, LengthGen, Position, Stroke,
                      register)


@register("rotate_square")
class RotateSquare(Stroke):
    center: Position
    size: Length
    size_gen = LengthGen(bias="small")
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