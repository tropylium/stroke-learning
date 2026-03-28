import drawsvg

from ..stroke import Color, Length, LengthGen, Position, Stroke, register


@register("circle")
class Circle(Stroke):
    center: Position
    fill_color: Color
    radius: Length
    radius_gen = LengthGen(bias="small")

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
