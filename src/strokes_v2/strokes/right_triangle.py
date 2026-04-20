import drawsvg

from ..stroke import (Angle, Color, Length, LengthGen, Position, Stroke,
                      register)


@register("right_triangle")
class RightTriangle(Stroke):
    center: Position
    size: Length
    size_gen = LengthGen(bias="small")
    rotation: Angle
    color: Color

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        drawing.append(
            drawsvg.Lines(
                *(
                    self.rotation.cartesian(self.center, self.size / 2).scale(
                        drawing.width
                    )
                ),
                *(
                    (self.rotation + Angle(value=0.25))
                    .cartesian(self.center, self.size / 2)
                    .scale(drawing.width)
                ),
                *(
                    (self.rotation + Angle(value=-0.25))
                    .cartesian(self.center, self.size / 2)
                    .scale(drawing.width)
                ),
                close="true",
                fill=self.color.to_rgb_hex(),
            )
        )
        return drawing
