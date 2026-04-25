import drawsvg

from ..stroke import (Angle, Color, Length, LengthGen, LengthTriangular, Position, PositionCentralBias, Stroke,
                      register)


@register("right_triangle")
class RightTriangle(Stroke):
    center: Position
    center_gen = PositionCentralBias(bias=2.0)
    size: Length
    size_gen = LengthTriangular(lo=0.2, mode=0.3, hi=0.6)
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
