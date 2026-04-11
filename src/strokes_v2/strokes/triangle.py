import drawsvg

from ..stroke import Color, Position, Stroke, register


@register("triangle")
class Triangle(Stroke):
    vertex1: Position
    vertex2: Position
    vertex3: Position
    color: Color

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        x1, y1 = self.vertex1.scale(drawing.width)
        x2, y2 = self.vertex2.scale(drawing.width)
        x3, y3 = self.vertex3.scale(drawing.width)
        triangle = drawsvg.Lines(
            x1, y1, x2, y2, x3, y3,
            fill=self.color.to_rgb_hex(),
            close="true",
        )
        drawing.append(triangle)
        return drawing
