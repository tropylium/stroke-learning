from typing import Literal

import drawsvg
from pydantic import BaseModel

from ..stroke import Color, Length, LengthGen, Position, Stroke, register


@register("shape")
class Shape(Stroke):
    center: Position
    fill_color: Color
    diameter: Length
    diameter_gen = LengthGen(bias="small")

    class Config(BaseModel):
        t: Literal["circle", "square", "diamond", "ring",
                   "tri_dr", "tri_ur", "tri_dl", "tri_ul"]

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        cx, cy = self.center.scale(drawing.width)
        d = self.diameter.scale(drawing.width)
        l, r = cx - d / 2, cx + d / 2   # left / right x
        tp, b = cy - d / 2, cy + d / 2  # top / bottom y
        match self.config.t:
            case "circle":
                drawing.append(drawsvg.Circle(
                    cx=cx, cy=cy, r=d / 2,
                    fill=self.fill_color.to_rgb_hex(), fill_opacity=1,
                ))
            case "square":
                drawing.append(drawsvg.Rectangle(
                    x=l, y=tp, width=d, height=d,
                    fill=self.fill_color.to_rgb_hex(), fill_opacity=1,
                ))
            case "diamond":
                drawing.append(drawsvg.Lines(
                    cx, tp, r, cy, cx, b, l, cy,
                    close="true",
                    fill=self.fill_color.to_rgb_hex(), fill_opacity=1,
                ))
            case "ring":
                drawing.append(drawsvg.Circle(
                    cx=cx, cy=cy, r=d / 2,
                    stroke=self.fill_color.to_rgb_hex(),
                    fill="none", stroke_width=d / 4,
                ))
            # Right triangles — right angle at the named corner,
            # legs along the bounding-box edges, hypotenuse along the diagonal.
            case "tri_dr":  # right angle at bottom-right
                drawing.append(drawsvg.Lines(
                    r, tp, r, b, l, b,
                    close="true",
                    fill=self.fill_color.to_rgb_hex(), fill_opacity=1,
                ))
            case "tri_ur":  # right angle at top-right
                drawing.append(drawsvg.Lines(
                    l, tp, r, tp, r, b,
                    close="true",
                    fill=self.fill_color.to_rgb_hex(), fill_opacity=1,
                ))
            case "tri_dl":  # right angle at bottom-left
                drawing.append(drawsvg.Lines(
                    l, tp, l, b, r, b,
                    close="true",
                    fill=self.fill_color.to_rgb_hex(), fill_opacity=1,
                ))
            case "tri_ul":  # right angle at top-left
                drawing.append(drawsvg.Lines(
                    l, tp, r, tp, l, b,
                    close="true",
                    fill=self.fill_color.to_rgb_hex(), fill_opacity=1,
                ))

        return drawing
