import drawsvg

from ..stroke import Color, Length, LengthGen, Position, Stroke, register


@register("rectangle")
class Rectangle(Stroke):
    center: Position
    fill_color: Color
    width: Length
    height: Length
    width_gen = LengthGen(bias="small")
    height_gen = LengthGen(bias="small")

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        cx, cy = self.center.scale(drawing.width)
        w = self.width.scale(drawing.width)
        h = self.height.scale(drawing.width)
        drawing.append(drawsvg.Rectangle(
            x=cx - w / 2,
            y=cy - h / 2,
            width=w,
            height=h,
            fill=self.fill_color.to_rgb_hex(),
            fill_opacity=1,
        ))
        return drawing
