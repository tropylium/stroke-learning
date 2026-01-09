"""Registry for dynamic stroke loading."""

from .circle import Circle
from .rectangle import Rectangle
from .stroke import Stroke

# Registry mapping stroke names to their classes
STROKE_REGISTRY = {
    "circle": Circle,
    "rectangle": Rectangle,
}


def get_stroke(stroke_name: str) -> Stroke:
    """
    Factory function to create a stroke instance based on name.
    
    Args:
        stroke_name: Name of the stroke (e.g., "circle", "rectangle")
        
    Returns:
        Instantiated stroke object
        
    Raises:
        ValueError: If stroke_name is not recognized
    """
    if stroke_name not in STROKE_REGISTRY:
        available = ", ".join(STROKE_REGISTRY.keys())
        raise ValueError(
            f"Unknown stroke type: {stroke_name}. "
            f"Available strokes: {available}"
        )
    
    stroke_class = STROKE_REGISTRY[stroke_name]
    return stroke_class()


__all__ = ["get_stroke"]

