"""Registry for dynamic stroke loading."""

from typing import Type

from omegaconf import DictConfig

from .circle import Circle
from .line import Line
from .pen_qbc import PenQBC
from .pixel import Pixel
from .qbc import QBC
from .rectangle import Rectangle
from .simple_gradient import SimpleGradient
from .solid_line import SolidLine
from .stroke import Stroke
from .triangle import Triangle

# Registry mapping stroke names to their stroke classes
REGISTRY: dict[str, Type[Stroke]] = {
    "circle": Circle,
    "qbc": QBC,
    "pen_qbc": PenQBC,
    "rectangle": Rectangle,
    "line": Line,
    "triangle": Triangle,
    "pixel": Pixel,
    "simple_gradient": SimpleGradient,
    "solid_line": SolidLine,
}


def get_stroke_class(stroke_name: str) -> Type[Stroke]:
    """
    Get a stroke class by name.

    Args:
        stroke_name: Name of the stroke (e.g., "circle", "rectangle", "line")

    Returns:
        Stroke class (not instantiated)

    Raises:
        ValueError: If stroke_name is not recognized

    Example:
        stroke_class = get_stroke_class("circle")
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


def get_stroke(config: DictConfig) -> Stroke:
    stroke_class = get_stroke_class(config.name)
    stroke_config = stroke_class.ConfigClass(**config)
    return stroke_class(stroke_config)


def to_config_dict(stroke: Stroke) -> DictConfig:
    return stroke.config.model_dump()


__all__ = ["get_stroke"]
