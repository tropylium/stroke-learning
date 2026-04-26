from typing import Literal

import drawsvg
from pydantic import BaseModel

from ..stroke import (Angle, Color, Length, LengthTriangular, Position, PositionCentralBias, Stroke,
                      register)


@register("arc")
class Arc(Stroke):
    """Circular arc defined by center, radius, start/end angles, and stroke.

    The arc is drawn on a circle of radius ``size / 2`` centred at ``center``,
    between the two points ``start_angle`` and ``end_angle`` on that circle.
    Because the underlying shape is a circle, SVG's rx/ry are equal and the
    x-axis rotation is meaningless — we fix ``rot=0``.

    Which of the four SVG arcs (two choices of large/small × two choices of
    sweep direction) is drawn is controlled by ``Config.mode``:

    * ``"short"`` — minor arc: whichever of the two arcs has the smaller
      angular span (≤ half the circle), regardless of sweep direction.
    * ``"long"``  — major arc: whichever has the larger angular span.
    * ``"cw"``    — clockwise visually from start to end (SVG sweep=1 in its
      y-down coordinate system), choosing large/small to match.
    * ``"ccw"``   — counter-clockwise visually from start to end (SVG sweep=0).

    Note on angle convention: ``Angle.cartesian`` uses SVG y-down, so the
    "positive-angle" direction (increasing θ) is visually clockwise.
    """

    center: Position
    center_gen = PositionCentralBias(bias=2.0)
    size: Length
    size_gen = LengthTriangular(lo=0.2, mode=0.3, hi=0.6)
    start_angle: Angle
    end_angle: Angle
    color: Color
    stroke_width: Length
    stroke_width_gen = LengthTriangular(lo=0.05, mode=0.15, hi=0.4)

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
                # Minor arc: pick whichever sweep direction yields the shorter
                # traversal.  If the CW span is ≤ half a turn, sweep CW;
                # otherwise the CCW span is shorter — sweep CCW.
                large_arc = 0
                sweep = 1 if delta <= 0.5 else 0
            case "long":
                large_arc = 1
                sweep = 1 if delta > 0.5 else 0
            case "cw":
                # Always sweep in the positive-angle direction.
                sweep = 1
                large_arc = 1 if delta > 0.5 else 0
            case "ccw":
                # Always sweep in the negative-angle direction, whose span is
                # (1 - delta); large arc when that span exceeds 0.5.
                sweep = 0
                large_arc = 1 if delta < 0.5 else 0

        sx, sy = start_pt.scale(drawing.width)
        ex, ey = end_pt.scale(drawing.width)
        r = self.size.scale(drawing.width) / 2

        path = drawsvg.Path(
            stroke=self.color.to_rgb_hex(),
            stroke_width=self.stroke_width.scale(drawing.width),
            fill="none",
            stroke_linecap="round",
        )
        drawing.append(
            path.M(sx, sy).A(
                r, r,
                rot=0,
                large_arc=large_arc,
                sweep=sweep,
                ex=ex,
                ey=ey,
            )
        )
        return drawing
