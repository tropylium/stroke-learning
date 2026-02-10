from typing import NamedTuple, Type

"""Registry for dynamic stroke generator loading."""

from .circle import CircleGenerator, CircleParams
from .line import LineGenerator, LineParams
from .rectangle import RectangleGenerator, RectangleParams
from .stroke import StrokeGenerator, StrokeParams


class StrokeRegistry(NamedTuple):
    Generator: Type[StrokeGenerator]
    Params: Type[StrokeParams]


# Registry mapping stroke names to their generator classes
REGISTRY = {
    "circle": StrokeRegistry(CircleGenerator, CircleParams),
    "rectangle": StrokeRegistry(RectangleGenerator, RectangleParams),
    "line": StrokeRegistry(LineGenerator, LineParams),
}


def get_stroke(stroke_name: str) -> StrokeRegistry:
    """
    Factory function to create a stroke generator instance based on name.
    
    Args:
        stroke_name: Name of the stroke (e.g., "circle", "rectangle")
        
    Returns:
        Instantiated stroke generator object
        
    Raises:
        ValueError: If stroke_name is not recognized
    """
    if stroke_name not in REGISTRY:
        available = ", ".join(REGISTRY.keys())
        raise ValueError(
            f"Unknown stroke type: {stroke_name}. "
            f"Available strokes: {available}"
        )

    return REGISTRY[stroke_name]


__all__ = ["get_stroke"]
