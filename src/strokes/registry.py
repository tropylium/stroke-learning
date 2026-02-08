"""Registry for dynamic stroke generator loading."""

from .circle import CircleGenerator
from .rectangle import RectangleGenerator
from .stroke import StrokeGenerator

# Registry mapping stroke names to their generator classes
GENERATOR_REGISTRY = {
    "circle": CircleGenerator,
    "rectangle": RectangleGenerator,
}


def get_generator(stroke_name: str) -> StrokeGenerator:
    """
    Factory function to create a stroke generator instance based on name.
    
    Args:
        stroke_name: Name of the stroke (e.g., "circle", "rectangle")
        
    Returns:
        Instantiated stroke generator object
        
    Raises:
        ValueError: If stroke_name is not recognized
    """
    if stroke_name not in GENERATOR_REGISTRY:
        available = ", ".join(GENERATOR_REGISTRY.keys())
        raise ValueError(
            f"Unknown stroke type: {stroke_name}. "
            f"Available strokes: {available}"
        )
    
    generator_class = GENERATOR_REGISTRY[stroke_name]
    return generator_class()


__all__ = ["get_generator"]

