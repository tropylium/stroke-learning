import drawsvg

from ..stroke import Color, Length, LengthGen, Position, Stroke, register


@register("qbc")
class QBC(Stroke):
    p0: Position
    p1: Position
    p2: Position
    color: Color
    stroke_width: Length
    stroke_width_gen = LengthGen(bias="small")

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        path = drawsvg.Path(
            stroke=self.color.to_rgb_hex(),
            stroke_width=self.stroke_width.scale(drawing.width),
            fill="none",
            stroke_linecap="round",
        )
        drawing.append(
            path.M(*self.p0.scale(drawing.width)).Q(
                *self.p1.scale(drawing.width), *self.p2.scale(drawing.width)
            )
        )
        return drawing
