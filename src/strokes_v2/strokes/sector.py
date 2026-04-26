from typing import Literal

import drawsvg
from pydantic import BaseModel

from ..stroke import (Angle, Color, Length, LengthTriangular, Position, PositionCentralBias, Stroke,
                      register)


@register("sector")
class Sector(Stroke):
    """Filled circular sector ("pie slice") bounded by an arc and two radii.

    Geometrically identical to :class:`Arc` in how the arc itself is traced —
    same ``center``, ``size`` (= 2·radius), ``start_angle``/``end_angle``, and
    same ``Config.mode`` options — but the resulting path additionally draws
    a straight line from the arc's end point to ``center`` and closes back to
    the start point, producing a filled pie slice.

    ``Config.mode`` selects which of the four SVG arcs forms the curved edge:

    * ``"short"`` — minor arc (angular span ≤ ½ turn).
    * ``"long"``  — major arc (angular span > ½ turn).
    * ``"cw"``    — arc traced clockwise (visually, in SVG y-down).
    * ``"ccw"``   — arc traced counter-clockwise (visually).

    For ``"long"`` (and for ``"cw"``/``"ccw"`` when the implied arc span
    exceeds ½ turn) the resulting shape is a reflex sector — i.e. the filled
    region is the larger of the two wedges carved out of the disk.
    """

    center: Position
    center_gen = PositionCentralBias(bias=2.0)
    size: Length
    size_gen = LengthTriangular(lo=0.2, mode=0.3, hi=0.6)
    start_angle: Angle
    end_angle: Angle
    color: Color

    class Config(BaseModel):
        mode: Literal["short", "long", "cw", "ccw"]

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        start_pt = self.start_angle.cartesian(self.center, self.size / 2)
        end_pt = self.end_angle.cartesian(self.center, self.size / 2)

        # Angular span in the positive-angle direction (visually clockwise in
        # SVG y-down), in [0, 1).  Angle.__sub__ takes mod 1.0.
        delta = (self.end_angle - self.start_angle).value

        match self.config.mode:
            case "short":
                large_arc = 0
                sweep = 1 if delta <= 0.5 else 0
            case "long":
                large_arc = 1
                sweep = 1 if delta > 0.5 else 0
            case "cw":
                sweep = 1
                large_arc = 1 if delta > 0.5 else 0
            case "ccw":
                sweep = 0
                large_arc = 1 if delta < 0.5 else 0

        sx, sy = start_pt.scale(drawing.width)
        ex, ey = end_pt.scale(drawing.width)
        cx, cy = self.center.scale(drawing.width)
        r = self.size.scale(drawing.width) / 2

        path = drawsvg.Path(
            fill=self.color.to_rgb_hex(),
            fill_opacity=1,
            stroke="none",
        )
        drawing.append(
            path.M(sx, sy)
                .A(r, r, rot=0, large_arc=large_arc, sweep=sweep, ex=ex, ey=ey)
                .L(cx, cy)
                .Z()
        )
        return drawing
