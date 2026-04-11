import math

import drawsvg

from ..stroke import Color, Length, LengthGen, Position, Stroke, register


@register("pixel")
class Pixel(Stroke):
    position: Position
    color: Color
    resolution: Length
    resolution_gen = LengthGen(bias="small", bias_weight=3.0)

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        canvas_size = drawing.width
        pixels_per_side = math.ceil(1 / self.resolution.value)

        pixel_size = canvas_size / pixels_per_side
        
        # Truncate to top left corner
        x = pixel_size * int(self.position.x * pixels_per_side)
        y = pixel_size * int(self.position.y * pixels_per_side)

        rect = drawsvg.Rectangle(
            x=x,
            y=y,
            width=pixel_size,
            height=pixel_size,
            fill=self.color.to_rgb_hex(),
            fill_opacity=1,
        )
        drawing.append(rect)
        return drawing

