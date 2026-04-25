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


@register("simple_gradient")
class SimpleGradient(Stroke):
    color_start: Color
    color_end: Color
    orientation: Angle
    center: Position
    center_gen = PositionCentralBias(bias=2.0)
    radius: Length
    radius_gen = LengthTriangular(lo=0.1, mode=0.15, hi=0.4)

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        canvas_size = drawing.width
        x, y = self.center.scale(drawing.width)

        gradient = drawsvg.LinearGradient(
            x1=0,
            y1=0,
            x2=1,
            y2=0,
            gradientTransform=f"rotate({self.orientation.degrees()}, 0.5, 0.5)",
            gradientUnits="objectBoundingBox",
        )
        gradient.add_stop("5%", self.color_start.to_rgb_hex())
        gradient.add_stop("95%", self.color_end.to_rgb_hex())

        drawing.append(
            drawsvg.Circle(
                cx=x,
                cy=y,
                r=self.radius.scale(canvas_size),  # hardcoded radius for now
                fill=gradient,
            )
        )

        return drawing
