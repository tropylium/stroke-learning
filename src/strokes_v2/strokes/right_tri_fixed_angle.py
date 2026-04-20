import drawsvg
from pydantic import BaseModel

from ..stroke import (Angle, Color, Length, LengthGen, Position, Stroke,
                      register)


@register("right_tri_fixed_angle")
class RightTriFixedAngle(Stroke):
    center: Position
    size: Length
    size_gen = LengthGen(bias="small")
    color: Color

    class Config(BaseModel):
        rot: float = 0.25

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        angle = Angle(self.config.rot)
        drawing.append(
            drawsvg.Lines(
                *(
                    angle.cartesian(self.center, self.size / 2).scale(
                        drawing.width
                    )
                ),
                *(
                    (angle + Angle(value=0.25))
                    .cartesian(self.center, self.size / 2)
                    .scale(drawing.width)
                ),
                *(
                    (angle + Angle(value=-0.25))
                    .cartesian(self.center, self.size / 2)
                    .scale(drawing.width)
                ),
                close="true",
                fill=self.color.to_rgb_hex(),
            )
        )
        return drawing
