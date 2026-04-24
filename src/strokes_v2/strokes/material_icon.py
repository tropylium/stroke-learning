import re
from functools import lru_cache
from pathlib import Path

import drawsvg
from pydantic import BaseModel, model_validator

from ..stroke import (
    Color,
    Length,
    LengthTriangular,
    Position,
    PositionCentralBias,
    Stroke,
    register,
)

# Resolved relative to CWD; same convention as create_stroke_dataset.py.
MATERIAL_ICONS_DIR = Path("data/material_icons")
ICON_VIEWBOX = 24  # material-design-icons are all drawn in a 24x24 viewBox


@lru_cache(maxsize=None)
def _icon_inner_svg(name: str) -> str:
    """Return the element content of ``<name>.svg`` with explicit fills
    stripped (except ``fill="none"`` on transparent background rects), so
    the caller can set a default fill on a wrapping ``<g>``.
    """
    path = MATERIAL_ICONS_DIR / f"{name}.svg"
    if not path.is_file():
        raise FileNotFoundError(
            f"Material icon not found: {path}. "
            f"Run download_material_icons.py first."
        )
    svg = path.read_text()
    m = re.search(r"<svg[^>]*>(.*)</svg>", svg, re.DOTALL)
    if m is None:
        raise ValueError(f"{path}: could not extract <svg> inner content.")
    inner = m.group(1)
    # Drop `fill="<anything>"` except `fill="none"` (preserves transparent
    # background rects).  Also grab the leading whitespace so we don't leave
    # double spaces.
    return re.sub(r'\s*fill="(?!none")[^"]*"', "", inner)


@register("material_icon")
class MaterialIcon(Stroke):
    center: Position
    fill_color: Color
    diameter: Length
    # Triangular diameter (bulk in (0.2, 0.5), skewed small) and central-
    # biased center keep the icon well inside the canvas and away from the
    # trivially-easy very-small / off-canvas regimes.
    diameter_gen = LengthTriangular(lo=0.2, mode=0.3, hi=0.6)
    center_gen = PositionCentralBias(bias=2.0)

    class Config(BaseModel):
        name: str  # e.g. "favorite", "star", "escalator_warning"

        @model_validator(mode="after")
        def _check_exists(self) -> "MaterialIcon.Config":
            if "/" in self.name or "\\" in self.name or self.name.startswith("."):
                raise ValueError(f"invalid icon name {self.name!r}")
            path = MATERIAL_ICONS_DIR / f"{self.name}.svg"
            if not path.is_file():
                raise ValueError(
                    f"material icon {self.name!r} not found at {path}; "
                    f"run download_material_icons.py"
                )
            return self

    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        cx, cy = self.center.scale(drawing.width)
        d = self.diameter.scale(drawing.width)
        s = d / ICON_VIEWBOX
        tx = cx - d / 2
        ty = cy - d / 2
        group = drawsvg.Group(
            transform=f"translate({tx},{ty}) scale({s})",
            fill=self.fill_color.to_rgb_hex(),
            fill_opacity=1,
        )
        group.append(drawsvg.Raw(_icon_inner_svg(self.config.name)))
        drawing.append(group)
        return drawing
