from abc import ABC, abstractmethod
from typing import Any, Type

import drawsvg
import torch
from pydantic import BaseModel
from pydantic_core import PydanticUndefinedType

# re-export stroke parameters for convenience
from .stroke_params import (
    _DEFAULT_GENS,
    Angle,
    AngleGen,
    Color,
    ColorGen,
    CustomLengthGen,
    CustomPositionGen,
    Length,
    LengthGen,
    LengthTriangular,
    Position,
    PositionCentralBias,
    PositionGen,
    Special,
    SpecialGen,
    StrokeParameter,
    StrokeParameterGen,
)


class Stroke(ABC):
    """
    Base class for all stroke types.

    Subclasses declare their stroke parameters as StrokeParameter type annotations
    and optionally override per-field generators with `<field>_gen` class attributes:

        class Circle(Stroke):
            center: Position
            fill_color: Color
            radius: Length
            radius_gen = LengthGen(bias="small")

            def draw(self, drawing): ...

    Subclasses may also declare a Pydantic ``Config`` inner class to expose
    configuration that controls how strokes are generated:

        class Shape(Stroke):
            class Config(BaseModel):
                t: Literal["circle", "square", "diamond", "ring"] = "circle"

            center: Position
            ...

    Configured variants are obtained via ``get_stroke_class``, which lazily
    creates and caches a dynamic subclass with the config baked in at the
    class level (``cls._config``).  All instances of that variant automatically
    use the baked-in config — no per-instance config kwarg needed:

        ShapeSquare = get_stroke_class("shape t=square")
        strokes = ShapeSquare.generate(100)          # all squares
        s = ShapeSquare.from_tensor(row)             # unambiguous — config known

    ``__init_subclass__`` auto-generates for each user-defined subclass:
      - ``_field_annotations``: ordered dict of field name → StrokeParameter type
      - ``_field_gens``:         ordered dict of field name → StrokeParameterGen
      - ``Config``:              default empty BaseModel if not declared
      - ``__init__(self, **stroke_param_kwargs)``
      - ``generate(cls, num, rng=None)``  — classmethod

    Dynamic configured variants (created by ``get_stroke_class``) skip
    ``__init_subclass__`` processing and inherit everything from their base.
    """

    # populated by __init_subclass__ on each concrete user-defined subclass
    _field_annotations: dict[str, type[StrokeParameter]]
    _field_gens: dict[str, StrokeParameterGen]

    # Pydantic Config model class — set by __init_subclass__
    Config: type[BaseModel]

    # Set on dynamic configured variants by get_stroke_class — never set on
    # user-defined subclasses directly.
    _config: "BaseModel | None"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        # Dynamic configured variants created by get_stroke_class carry _config
        # in their __dict__.  They inherit _field_annotations, _field_gens,
        # Config, __init__, and generate from the base class unchanged.
        if "_config" in cls.__dict__:
            return

        # ── Config ────────────────────────────────────────────────────────────
        if "Config" not in cls.__dict__ and not hasattr(cls, "Config"):
            cls.Config = type(f"{cls.__name__}Config", (BaseModel,), {})

        # ── Stroke param annotations ──────────────────────────────────────────
        gen_overrides: dict[str, StrokeParameterGen] = {
            name[:-4]: val
            for name, val in cls.__dict__.items()
            if name.endswith("_gen") and isinstance(val, StrokeParameterGen)
        }

        field_annotations: dict[str, type[StrokeParameter]] = {
            name: typ
            for name, typ in cls.__annotations__.items()
            if not name.endswith("_gen")
            and isinstance(typ, type)
            and issubclass(typ, StrokeParameter)
        }

        for name in gen_overrides:
            assert name in field_annotations, (
                f"'{name}_gen' on {cls.__name__} overrides unknown field '{name}'. "
                f"Declared fields: {list(field_annotations)}"
            )

        field_gens: dict[str, StrokeParameterGen] = {
            name: gen_overrides.get(name, _DEFAULT_GENS[typ])
            for name, typ in field_annotations.items()
        }

        cls._field_annotations = field_annotations
        cls._field_gens = field_gens

        # ── __init__ ──────────────────────────────────────────────────────────
        # All stroke params are required keyword arguments.  The config is
        # taken from the class-level _config (dynamic variant) if present,
        # otherwise defaults to cls.Config().
        # Note: uses type(self) rather than the closed-over cls so that dynamic
        # variants (which inherit this __init__) see their own _config.
        def __init__(self, **kwargs):
            object.__setattr__(self, "_params", {})
            baked = getattr(type(self), "_config", None)
            object.__setattr__(self, "config", baked if baked is not None else cls.Config())
            for name in field_gens:
                if name not in kwargs:
                    raise TypeError(
                        f"{type(self).__name__}.__init__() missing required field '{name}'. "
                        f"Use {type(self).__name__}.generate() for random construction."
                    )
                setattr(self, name, kwargs[name])

        cls.__init__ = __init__

        # ── generate() ───────────────────────────────────────────────────────
        # Classmethod so dynamic variants (ShapeSquare.generate(100)) produce
        # instances of the correct configured class automatically.
        @classmethod
        def generate(klass, num: int, rng: torch.Generator | None = None):
            return [
                klass(**{name: gen.sample(rng) for name, gen in klass._field_gens.items()})
                for _ in range(num)
            ]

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
        """Return the stroke's parameters as an ordered list."""
        return list(self._params.values())

    @classmethod
    def from_param_list(cls, params: list[StrokeParameter]) -> "Stroke":
        """Reconstruct a stroke from an ordered list of StrokeParameter instances.

        For configured variants (``ShapeSquare.from_param_list(...)``) the
        baked-in config is used automatically.
        """
        n_fields = len(cls._field_annotations)
        if len(params) < n_fields:
            raise ValueError(
                f"{cls.__name__}.from_param_list() expects at least "
                f"{n_fields} parameters, got {len(params)}."
            )
        return cls(**{name: params[i] for i, name in enumerate(cls._field_annotations)})

    @classmethod
    def batch_to_tensor(cls, strokes: list["Stroke"]) -> torch.Tensor:
        return torch.stack([stroke.to_tensor() for stroke in strokes])

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "Stroke":
        """Reconstruct a stroke from a (num_params, 4) tensor.

        For configured variants (``ShapeSquare.from_tensor(...)``) the
        baked-in config is used automatically.
        """
        return cls(**{
            name: typ.from_tensor_row(tensor[i])
            for i, (name, typ) in enumerate(cls._field_annotations.items())
        })

    @classmethod
    def batch_from_tensor(cls, tensor: torch.Tensor) -> list["Stroke"]:
        return [cls.from_tensor(tensor[i]) for i in range(tensor.shape[0])]

    def __repr__(self) -> str:
        parts = [f"{name}={param}" for name, param in self._params.items()]
        # Show config values that are required (no default) or differ from default
        actual_cls = type(self)
        for key, field_info in actual_cls.Config.model_fields.items():
            val = getattr(self.config, key)
            default = field_info.default
            if isinstance(default, PydanticUndefinedType) or val != default:
                parts.append(f"{key}={val!r}")
        # Use base class name for configured variants to keep repr readable
        base_name = actual_cls.__bases__[0].__name__ if getattr(actual_cls, "_config", None) is not None else actual_cls.__name__
        return f"{base_name}({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_STROKE_REGISTRY: dict[str, Type[Stroke]] = {}
_CONFIGURED_CACHE: dict[str, Type[Stroke]] = {}


def register(name: str):
    """Class decorator that registers a Stroke subclass by name."""
    def decorator(cls: Type[Stroke]) -> Type[Stroke]:
        _STROKE_REGISTRY[name] = cls
        return cls
    return decorator


def get_stroke_class(name_str: str) -> Type[Stroke]:
    """Return a fully-configured stroke class for the given name string.

    Format: ``"registry_name [key=value ...]"``

    For plain names ``"circle"`` the registered class is returned directly.
    For parameterised names ``"shape t=square"`` a dynamic subclass is lazily
    created with the validated config baked in as ``cls._config``, then cached
    so repeated calls with the same string return the identical class object.

    kv pairs are sorted canonically so ``"shape t=square"`` and
    ``"shape  t=square"`` both resolve to the same cached class.

    Raises:
        KeyError:         unknown registry name
        ValidationError:  invalid config key/value (from Pydantic)
        ValueError:       malformed token (not ``key=value``)
    """
    parts = name_str.split()
    if not parts:
        raise ValueError("get_stroke_class: empty name string.")

    registry_name = parts[0]
    kv_pairs = sorted(parts[1:])
    canonical = " ".join([registry_name] + kv_pairs)

    if canonical in _CONFIGURED_CACHE:
        return _CONFIGURED_CACHE[canonical]

    base_cls = _STROKE_REGISTRY.get(registry_name)
    if base_cls is None:
        raise KeyError(
            f"Unknown stroke '{registry_name}'. Registered: {list(_STROKE_REGISTRY)}"
        )

    if not kv_pairs:
        _CONFIGURED_CACHE[canonical] = base_cls
        return base_cls

    # Parse k=v tokens into a raw dict; Pydantic handles type coercion.
    raw: dict[str, str] = {}
    for token in kv_pairs:
        if "=" not in token:
            raise ValueError(f"get_stroke_class: expected 'key=value', got '{token!r}'.")
        key, val = token.split("=", 1)
        raw[key] = val

    config = base_cls.Config.model_validate(raw)

    # Dynamic subclass — _config in __dict__ signals __init_subclass__ to skip
    # all field/generator processing (inherits everything from base_cls).
    variant = type(f"{base_cls.__name__}[{canonical}]", (base_cls,), {"_config": config})

    _CONFIGURED_CACHE[canonical] = variant
    return variant


__all__ = [
    "Stroke",
    "register",
    "get_stroke_class",
    "Color",
    "ColorGen",
    "Length",
    "LengthGen",
    "CustomLengthGen",
    "LengthTriangular",
    "Position",
    "PositionGen",
    "CustomPositionGen",
    "PositionCentralBias",
    "Special",
    "SpecialGen",
    "Angle",
    "AngleGen",
]
