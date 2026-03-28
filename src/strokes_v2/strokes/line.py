import drawsvg

from ..stroke import Color, Length, LengthGen, Position, Stroke, register


@register("line")
class Line(Stroke):
    start_point: Position
    end_point: Position
    stroke_color: Color
    stroke_width: Length
    stroke_width_gen = LengthGen(bias="small")

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        sx, sy = self.start_point.scale(drawing.width)
        ex, ey = self.end_point.scale(drawing.width)
        drawing.append(drawsvg.Line(
            sx=sx,
            sy=sy,
            ex=ex,
            ey=ey,
            stroke=self.stroke_color.to_rgb_hex(),
            stroke_width=self.stroke_width.scale(drawing.width),
            stroke_linecap="round",
        ))
        return drawing
