import drawsvg

from ..stroke import Color, Length, LengthGen, Position, Stroke, register


@register("rectangle_corners")
class RectangleCorners(Stroke):
    corner_1: Position
    corner_2: Position
    fill_color: Color

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        x1, y1 = self.corner_1.scale(drawing.width)
        x2, y2 = self.corner_2.scale(drawing.width)
        drawing.append(drawsvg.Rectangle(
            x=min(x1, x2),
            y=min(y1, y2),
            width=abs(x1 - x2),
            height=abs(y1 - y2),
            fill=self.fill_color.to_rgb_hex(),
            fill_opacity=1,
        ))
        return drawing
