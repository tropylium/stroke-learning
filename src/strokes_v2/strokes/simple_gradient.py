import drawsvg

from ..stroke import (Color, Length, LengthGen, Position, Special, SpecialGen,
                      Stroke, register)


@register("simple_gradient")
class SimpleGradient(Stroke):
    color_start: Color
    color_end: Color
    orientation: Special

    

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        canvas_size = drawing.width
        direction = "horizontal" if self.orientation.value < 0.5 else "vertical"
        gradient = drawsvg.LinearGradient(
            id="gradient",
            x1=0,
            y1=0,
            x2=canvas_size if direction == "horizontal" else 0,
            y2=0 if direction == "horizontal" else canvas_size,
        )
        gradient.add_stop(0, self.color_start.to_rgb_hex())
        gradient.add_stop(1.0, self.color_end.to_rgb_hex())
        drawing.append(drawsvg.Rectangle(
            x=0,
            y=0,
            width=canvas_size,
            height=canvas_size,
            fill=gradient,
        ))

        return drawing
