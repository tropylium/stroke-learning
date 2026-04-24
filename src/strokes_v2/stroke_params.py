import math
from abc import ABC, abstractmethod
from typing import Callable

import torch

# ---------------------------------------------------------------------------
# Abstract bases
# ---------------------------------------------------------------------------

class StrokeParameter(ABC):
    """Holds a single concrete parameter value."""

    TYPE_LABEL: int  # subclasses declare their integer type label

    @abstractmethod
    def to_tensor(self) -> torch.Tensor:
        """Return a (4,) float tensor: [type_label, data0, data1, data2]."""
        raise NotImplementedError

    def to_fixed_arg(self) -> str:
        """Stringify the value in ``fixed(slot=<this>)`` notation.

        Must round-trip through ``pipeline._parse_value`` (scalar or
        parenthesised float tuple).  Subclasses that can appear in a
        ``VariantState.fixed_slots`` must override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support fixed-arg stringification."
        )

    @classmethod
    @abstractmethod
    def from_tensor_row(cls, row: torch.Tensor) -> "StrokeParameter":
        """Reconstruct from a (4,) row produced by to_tensor()."""
        raise NotImplementedError

    @classmethod
    def from_values(cls, values: tuple[float, ...]) -> "StrokeParameter":
        """Construct from a tuple of floats for exact-value pinning.

        Subclasses must override this. The default raises to give a clear error
        when an unsupported type is used in a ``fixed(slot=value)`` expression.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not support exact-value pinning via from_values()."
        )

    @abstractmethod
    def __str__(self) -> str:
        raise NotImplementedError


class StrokeParameterGen(ABC):
    """Describes how to sample a StrokeParameter value."""

    @abstractmethod
    def sample(self, rng: torch.Generator | None = None) -> StrokeParameter:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Null
# ---------------------------------------------------------------------------


class Null(StrokeParameter):
    TYPE_LABEL = 0

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([self.TYPE_LABEL, 0.0, 0.0, 0.0])

    @classmethod
    def from_tensor_row(cls, row: torch.Tensor) -> "Null":
        return cls()

    def __str__(self) -> str:
        return "Null()"


class NullGen(StrokeParameterGen):
    def sample(self, rng: torch.Generator | None = None) -> Null:
        return Null()


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------

class Position(StrokeParameter):
    TYPE_LABEL = 1

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([self.TYPE_LABEL, self.x, self.y, 0.0])

    @classmethod
    def from_tensor_row(cls, row: torch.Tensor) -> "Position":
        return cls(x=row[1].item(), y=row[2].item())

    @classmethod
    def from_values(cls, values: tuple[float, ...]) -> "Position":
        if len(values) != 2:
            raise ValueError(f"Position requires 2 values (x, y), got {len(values)}.")
        return cls(x=values[0], y=values[1])

    def scale(self, canvas_size: float) -> tuple[float, float]:
        return self.x * canvas_size, self.y * canvas_size

    def to_fixed_arg(self) -> str:
        return f"({self.x:.2f}, {self.y:.2f})"

    def __str__(self) -> str:
        return f"Position(x={self.x:.2f}, y={self.y:.2f})"


class PositionGen(StrokeParameterGen):
    def sample(self, rng: torch.Generator | None = None) -> Position:
        x, y = torch.rand(2, generator=rng).tolist()
        return Position(x=x, y=y)


class CustomPositionGen(PositionGen):
    """``PositionGen`` that delegates sampling to a caller-supplied fn.

    ``fn`` is called with the active ``torch.Generator`` (possibly ``None``)
    and must return a ``(x, y)`` pair of floats in canvas coordinates.
    """

    def __init__(self, fn: Callable[[torch.Generator | None], tuple[float, float]]):
        self.fn = fn

    def sample(self, rng: torch.Generator | None = None) -> Position:
        x, y = self.fn(rng)
        return Position(x=float(x), y=float(y))


class PositionCentralBias(CustomPositionGen):
    """Samples positions on ``[0, 1]^2`` biased toward the canvas center.

    Each axis independently draws ``u ~ Uniform(-1, 1)`` and maps to
    ``0.5 + 0.5 * sign(u) * |u|^(1 + bias)``.  ``bias=0`` recovers the
    uniform distribution on ``[0, 1]^2``; larger values pull mass toward
    ``(0.5, 0.5)`` (e.g. ``bias=1`` gives median axis-offset ``0.125``).
    """

    def __init__(self, bias: float):
        if bias < 0:
            raise ValueError(f"PositionCentralBias bias must be >= 0, got {bias}")
        self.bias = bias
        exponent = 1.0 + bias

        def _sample(rng: torch.Generator | None) -> tuple[float, float]:
            u = torch.rand(2, generator=rng) * 2.0 - 1.0
            xy = 0.5 + 0.5 * torch.sign(u) * torch.abs(u).pow(exponent)
            return xy[0].item(), xy[1].item()

        super().__init__(_sample)


# ---------------------------------------------------------------------------
# Color
# ---------------------------------------------------------------------------

class Color(StrokeParameter):
    TYPE_LABEL = 2

    def __init__(self, r: float, g: float, b: float):
        self.r = r
        self.g = g
        self.b = b

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([self.TYPE_LABEL, self.r, self.g, self.b])

    @classmethod
    def from_tensor_row(cls, row: torch.Tensor) -> "Color":
        return cls(r=row[1].item(), g=row[2].item(), b=row[3].item())

    @classmethod
    def from_values(cls, values: tuple[float, ...]) -> "Color":
        if len(values) != 3:
            raise ValueError(f"Color requires 3 values (r, g, b), got {len(values)}.")
        return cls(r=values[0], g=values[1], b=values[2])

    def to_rgb_hex(self) -> str:
        return f"rgb({int(256*self.r)}, {int(256*self.g)}, {int(256*self.b)})"

    def to_fixed_arg(self) -> str:
        return f"({self.r:.2f}, {self.g:.2f}, {self.b:.2f})"

    def __str__(self) -> str:
        return f"Color(r={self.r:.2f}, g={self.g:.2f}, b={self.b:.2f})"


class ColorGen(StrokeParameterGen):
    def sample(self, rng: torch.Generator | None = None) -> Color:
        r, g, b = torch.rand(3, generator=rng).tolist()
        return Color(r=r, g=g, b=b)


# ---------------------------------------------------------------------------
# Length
# ---------------------------------------------------------------------------

class Length(StrokeParameter):
    TYPE_LABEL = 3

    def __init__(self, value: float):
        self.value = value

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([self.TYPE_LABEL, self.value, 0.0, 0.0])

    @classmethod
    def from_tensor_row(cls, row: torch.Tensor) -> "Length":
        return cls(value=row[1].item())

    @classmethod
    def from_values(cls, values: tuple[float, ...]) -> "Length":
        if len(values) != 1:
            raise ValueError(f"Length requires 1 value, got {len(values)}.")
        return cls(value=values[0])

    def scale(self, canvas_size: float) -> float:
        return self.value * canvas_size

    def __add__(self, other: "Length") -> "Length":
        return Length(value=(self.value + other.value))

    def __sub__(self, other: "Length") -> "Length":
        return Length(value=(self.value - other.value))

    def __mul__(self, other: float) -> "Length":
        return Length(value=(self.value * other))

    def __truediv__(self, other: float) -> "Length":
        return Length(value=(self.value / other))

    def to_fixed_arg(self) -> str:
        return f"{self.value:.2f}"

    def __str__(self) -> str:
        return f"Length(value={self.value:.2f})"


class LengthGen(StrokeParameterGen):

    def __init__(self, bias: str | None = None, bias_weight: float = 3.0):
        self.bias = bias
        self.bias_weight = bias_weight

    def sample(self, rng: torch.Generator | None = None) -> Length:
        if self.bias == "small":
            value = (
                0.01
                + 0.99
                * (
                    torch.exp(self.bias_weight * torch.rand(1, generator=rng))
                    / torch.exp(torch.tensor(self.bias_weight))
                ).item()
            )
        else:
            value = torch.rand(1, generator=rng).item()
        return Length(value=value)


class CustomLengthGen(LengthGen):
    """``LengthGen`` that delegates value sampling to a caller-supplied fn.

    ``fn`` is called with the active ``torch.Generator`` (possibly ``None``)
    and must return a single ``float``.  Use this when the built-in ``bias``
    modes can't express the distribution you need (e.g. triangular,
    truncated normal, mixture).
    """

    def __init__(self, fn: Callable[[torch.Generator | None], float]):
        self.fn = fn

    def sample(self, rng: torch.Generator | None = None) -> Length:
        return Length(value=float(self.fn(rng)))


class LengthTriangular(CustomLengthGen):
    """Triangular distribution on ``[lo, hi]`` with peak at ``mode``.

    Concentrates mass around ``mode`` and avoids the tails where very
    small values collapse to sub-pixel blobs (trivially easy under MSE)
    and very large ones are disproportionately penalised.
    """

    def __init__(self, lo: float, mode: float, hi: float):
        if not lo < mode < hi:
            raise ValueError(
                f"LengthTriangular requires lo < mode < hi; "
                f"got lo={lo}, mode={mode}, hi={hi}."
            )
        self.lo, self.mode, self.hi = lo, mode, hi
        c = (mode - lo) / (hi - lo)
        span = hi - lo

        def _sample(rng: torch.Generator | None) -> float:
            u = torch.rand(1, generator=rng).item()
            if u < c:
                return lo + ((u * c) ** 0.5) * span
            return hi - (((1.0 - u) * (1.0 - c)) ** 0.5) * span

        super().__init__(_sample)


class Angle(StrokeParameter):
    """
    Represents rotation angle as proportion of a full rotation (1 unit = 2pi radians = 360 degrees)
    """

    TYPE_LABEL = 4

    def __init__(self, value: float):
        self.value = value

    def degrees(self) -> float:
        return self.value * 360.0

    def cartesian(self, center: Position, radius: Length) -> Position:
        x = center.x + radius.value * math.cos(self.value * 2 * math.pi)
        y = center.y + radius.value * math.sin(self.value * 2 * math.pi)
        return Position(x=x, y=y)

    def __add__(self, other: "Angle") -> "Angle":
        return Angle(value=(self.value + other.value) % 1.0)

    def __sub__(self, other: "Angle") -> "Angle":
        return Angle(value=(self.value - other.value) % 1.0)

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([self.TYPE_LABEL, self.value, 0.0, 0.0])

    @classmethod
    def from_tensor_row(cls, row: torch.Tensor) -> "Angle":
        return cls(value=row[1].item())

    @classmethod
    def from_values(cls, values: tuple[float, ...]) -> "Angle":
        if len(values) != 1:
            raise ValueError(f"Angle requires 1 value, got {len(values)}.")
        return cls(value=values[0])

    def to_fixed_arg(self) -> str:
        return f"{self.value:.2f}"

    def __str__(self) -> str:
        return f"Angle(value={self.value:.2f})"


class AngleGen(StrokeParameterGen):

    def __init__(self):
        pass

    def sample(self, rng: torch.Generator | None = None) -> Angle:
        return Angle(value=torch.rand(1, generator=rng).item())


# ---------------------------------------------------------------------------
# Special
# ---------------------------------------------------------------------------

class Special(StrokeParameter):
    TYPE_LABEL = 5

    def __init__(self, value: float):
        self.value = value

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([self.TYPE_LABEL, self.value, 0.0, 0.0])

    @classmethod
    def from_tensor_row(cls, row: torch.Tensor) -> "Special":
        return cls(value=row[1].item())

    @classmethod
    def from_values(cls, values: tuple[float, ...]) -> "Special":
        if len(values) != 1:
            raise ValueError(f"Special requires 1 value, got {len(values)}.")
        return cls(value=values[0])

    def to_fixed_arg(self) -> str:
        return f"{self.value:.2f}"

    def __str__(self) -> str:
        return f"Special(value={self.value:.2f})"


class SpecialGen(StrokeParameterGen):

    def __init__(self, bias: str | None = None):
        self.bias = bias

    def sample(self, rng: torch.Generator | None = None) -> Special:
        if self.bias == "small":
            value = (
                0.01
                + 0.99
                * (
                    torch.exp(5 * torch.rand(1, generator=rng))
                    / torch.exp(torch.tensor(5.0))
                ).item()
            )
        else:
            value = torch.rand(1, generator=rng).item()
        return Special(value=value)

# ---------------------------------------------------------------------------
# Type label → value class lookup (used by from_tensor_row dispatch)
# ---------------------------------------------------------------------------

PARAM_TYPE_BY_LABEL: dict[int, type[StrokeParameter]] = {
    Null.TYPE_LABEL: Null,
    Position.TYPE_LABEL: Position,
    Color.TYPE_LABEL: Color,
    Length.TYPE_LABEL: Length,
    Angle.TYPE_LABEL: Angle,
    Special.TYPE_LABEL: Special,
}

_DEFAULT_GENS: dict[type[StrokeParameter], StrokeParameterGen] = {
    Null: NullGen(),
    Position: PositionGen(),
    Color: ColorGen(),
    Length: LengthGen(),
    Angle: AngleGen(),
    Special: SpecialGen(),
}


def list_to_tensor(stroke_params: list[list[StrokeParameter]]) -> torch.Tensor:
    """
    Convert a batch of lists of stroke parameters to their tensor representation.
    """
    return torch.stack(
        [torch.stack([p.to_tensor() for p in params]) for params in stroke_params]
    )


def tensor_to_list(stroke_params: torch.Tensor) -> list[list[StrokeParameter]]:
    """
    Convert a batch of stroke parameters in its tensor representation to a list of stroke parameters.
    """
    bs = stroke_params.shape[0]

    result = []
    for i in range(bs):
        tensor_params = stroke_params[i]
        type_labels = tensor_params[:, 0].long().tolist()

        param_result = []
        for j, type_label in enumerate(type_labels):
            param = tensor_params[j]
            param_result.append(PARAM_TYPE_BY_LABEL[type_label].from_tensor_row(param))
        result.append(param_result)
    return result
