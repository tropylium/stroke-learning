from typing import Type

"""Registry for dynamic stroke loading."""

from .circle import Circle, CircleConfig, CircleParams
from .line import Line, LineConfig, LineParams
from .rectangle import Rectangle, RectangleConfig, RectangleParams
from .stroke import Stroke

# Registry mapping stroke names to their stroke classes
REGISTRY: dict[str, Type[Stroke]] = {
    "circle": Circle,
    "rectangle": Rectangle,
    "line": Line,
}


def get_stroke(stroke_name: str) -> Type[Stroke]:
    """
    Get a stroke class by name.

    Args:
        stroke_name: Name of the stroke (e.g., "circle", "rectangle", "line")

    Returns:
        Stroke class (not instantiated)

    Raises:
        ValueError: If stroke_name is not recognized

    Example:
        stroke_class = get_stroke("circle")
        config = CircleConfig()
        stroke = stroke_class(config)
        params = stroke.generate(N=10)
    """
    # Import choice here to avoid circular dependency
    # (Choice imports from registry in its implementation)
    if stroke_name == "choice":
        from .choice import Choice

        return Choice

    if stroke_name not in REGISTRY:
        available = ", ".join(list(REGISTRY.keys()) + ["choice"])
        raise ValueError(
            f"Unknown stroke type: {stroke_name}. "
            f"Available strokes: {available}"
        )

    return REGISTRY[stroke_name]


__all__ = ["get_stroke"]
