from abc import ABC, abstractmethod
from typing import Any, Type

import drawsvg
import torch

# re-export stroke parameters for convenience
from .stroke_params import (
    _DEFAULT_GENS,
    Angle,
    AngleGen,
    Color,
    ColorGen,
    Length,
    LengthGen,
    Position,
    PositionGen,
    Special,
    SpecialGen,
    StrokeParameter,
    StrokeParameterGen,
)


class Stroke(ABC):
    """
    Base class for all stroke types.

    Subclasses declare their parameters as class-level type annotations and
    optionally override the default generator for any field by defining a
    class attribute named `<field>_gen`:

        class Circle(Stroke):
            center: Position
            fill_color: Color
            radius: Length
            radius_gen = LengthGen(bias="small")  # override default

            def draw(self, drawing): ...

    __init_subclass__ inspects these declarations and auto-generates:
      - __init__(self, **kwargs): uses the provided kwarg value directly.
      - _field_annotations: ordered dict of field name → StrokeParameter type
      - _field_gens: ordered dict of field name → StrokeParameterGen instance
    """

    # populated by __init_subclass__ on each concrete subclass
    _field_annotations: dict[str, type[StrokeParameter]]
    _field_gens: dict[str, StrokeParameterGen]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        # collect *_gen overrides declared as class attributes
        gen_overrides: dict[str, StrokeParameterGen] = {
            name[:-4]: val
            for name, val in cls.__dict__.items()
            if name.endswith("_gen") and isinstance(val, StrokeParameterGen)
        }

        # collect field annotations (skip *_gen and non-StrokeParameter entries)
        field_annotations: dict[str, type[StrokeParameter]] = {
            name: typ
            for name, typ in cls.__annotations__.items()
            if not name.endswith("_gen")
            and isinstance(typ, type)
            and issubclass(typ, StrokeParameter)
        }

        # validate: every gen override must match a declared field
        for name in gen_overrides:
            assert name in field_annotations, (
                f"'{name}_gen' on {cls.__name__} overrides unknown field '{name}'. "
                f"Declared fields: {list(field_annotations)}"
            )

        # build per-field generator map
        field_gens: dict[str, StrokeParameterGen] = {
            name: gen_overrides.get(name, _DEFAULT_GENS[typ])
            for name, typ in field_annotations.items()
        }

        cls._field_annotations = field_annotations
        cls._field_gens = field_gens

        # __init__: strict, all fields required as keyword arguments
        def __init__(self, **kwargs):
            object.__setattr__(self, "_params", {})
            for name in field_gens:
                if name not in kwargs:
                    raise TypeError(
                        f"{cls.__name__}.__init__() missing required field '{name}'. "
                        f"Use {cls.__name__}.generate() for random construction."
                    )
                setattr(self, name, kwargs[name])

        cls.__init__ = __init__

        # generate(): samples all fields from their generators
        @classmethod
        def generate(klass, num: int, rng: torch.Generator | None = None):
            return [klass(**{name: gen.sample(rng) for name, gen in field_gens.items()}) for _ in range(num)]

        # allow for overriding the generate method
        if "generate" not in cls.__dict__:
            cls.generate = generate

    def __setattr__(self, name: str, value: Any, /) -> None:
        if isinstance(value, StrokeParameter):
            self._params[name] = value
        return super().__setattr__(name, value)

    @abstractmethod
    def draw(self, drawing: drawsvg.Drawing) -> drawsvg.Drawing:
        raise NotImplementedError

    def params(self) -> dict[str, StrokeParameter]:
        return self._params

    def num_params(self) -> int:
        return len(self._params)

    def to_tensor(self) -> torch.Tensor:
        """Return (num_params, 4) float tensor."""
        return torch.stack([p.to_tensor() for p in self._params.values()])

    def to_param_list(self) -> list[StrokeParameter]:
        """Return the stroke's parameters as an ordered list.

        The list contains exactly num_params entries in field-declaration order,
        with no Null padding. Suitable for passing directly to Augment.forward().
        """
        return list(self._params.values())

    @classmethod
    def from_param_list(cls, params: list[StrokeParameter]) -> "Stroke":
        """Reconstruct a stroke from an ordered list of StrokeParameter instances.

        Positionally maps params[i] to the i-th declared field. If the list is
        longer than the number of fields (e.g. it was padded), trailing entries
        are ignored. Raises ValueError if the list is shorter than the number of
        declared fields.
        """
        n_fields = len(cls._field_annotations)
        if len(params) < n_fields:
            raise ValueError(
                f"{cls.__name__}.from_param_list() expects at least "
                f"{n_fields} parameters, got {len(params)}."
            )
        kwargs = {
            name: params[i]
            for i, name in enumerate(cls._field_annotations)
        }
        return cls(**kwargs)

    @classmethod
    def batch_to_tensor(cls, strokes: list["Stroke"]) -> torch.Tensor:
        return torch.stack([stroke.to_tensor() for stroke in strokes])

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "Stroke":
        """Reconstruct a stroke instance from a (num_params, 4) tensor."""
        kwargs = {
            name: typ.from_tensor_row(tensor[i])
            for i, (name, typ) in enumerate(cls._field_annotations.items())
        }
        return cls(**kwargs)

    @classmethod
    def batch_from_tensor(cls, tensor: torch.Tensor) -> list["Stroke"]:
        return [cls.from_tensor(tensor[i]) for i in range(tensor.shape[0])]

    def __repr__(self) -> str:
        params_str = ", ".join(
            f"{name}={param}" for name, param in self._params.items()
        )
        return f"{type(self).__name__}({params_str})"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_STROKE_REGISTRY: dict[str, Type[Stroke]] = {}


def register(name: str):
    """Class decorator that registers a Stroke subclass by name."""
    def decorator(cls: Type[Stroke]) -> Type[Stroke]:
        _STROKE_REGISTRY[name] = cls
        return cls
    return decorator


def get_stroke_class(name: str) -> Type[Stroke]:
    if name not in _STROKE_REGISTRY:
        raise KeyError(
            f"Unknown stroke '{name}'. Registered: {list(_STROKE_REGISTRY)}"
        )
    return _STROKE_REGISTRY[name]

__all__ = [
    "Stroke",
    "register",
    "get_stroke_class",
    "Color",
    "ColorGen",
    "Length",
    "LengthGen",
    "Position",
    "PositionGen",
    "Special",
    "SpecialGen",
    "Angle",
    "AngleGen",
]
