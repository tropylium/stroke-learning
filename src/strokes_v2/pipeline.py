from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from .stroke import Stroke
from .stroke_params import Null, StrokeParameter


# ---------------------------------------------------------------------------
# FixedStage: the single fixed(...) stage in a pipeline spec
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FixedStage:
    """Parsed form of a ``fixed(...)`` call.

    Arguments must appear in this order (enforced at parse time):
      1. ``slot=value``  — zero or more named slots pinned to exact values
      2. ``slot``        — zero or more named slots with freely-sampled values
      3. ``k`` / ``lo-hi`` — at most one count or range; fixes that many randomly-
                             chosen slots from whatever remains after the named slots

    Example::

        circle+fixed(rotation=0.5, length, 1-2)
        # → pin rotation=0.5, freely fix length, then fix 1 or 2 more random slots
    """
    named_values: tuple[tuple[str, tuple[float, ...]], ...]  # (slot, values) pairs
    named_free:   tuple[str, ...]                # slot names with sampled values
    count:        tuple[int, int] | None         # (lo, hi) inclusive, or None


# ---------------------------------------------------------------------------
# PipelineSpec: the full parsed pipeline string
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelineSpec:
    stroke_name: str
    fixed_stage: FixedStage | None

    @property
    def implies_single_variant(self) -> bool:
        """True when there are no freely-sampled fixed slots.

        A variant is defined by the values of its free fixed slots. If there
        are none — either because there is no fixed stage, or because every
        fixed slot is pinned to an exact value — only one variant state is
        possible, so the whole dataset is a single pool.
        """
        fs = self.fixed_stage
        return fs is None or (not fs.named_free and fs.count is None)

    @staticmethod
    def parse(spec: str) -> PipelineSpec:
        """Parse a pipe-notation pipeline spec string.

        Format: ``"stroke_name"`` or ``"stroke_name+fixed(...)"``

        Only one ``fixed(...)`` stage is allowed. Raises ``ValueError`` for
        unknown stages, multiple fixed stages, or malformed arguments.
        """
        parts = [p.strip() for p in spec.split("+")]
        stroke_name = parts[0]
        if not stroke_name:
            raise ValueError("Pipeline spec must start with a stroke name.")

        fixed_stage: FixedStage | None = None
        for part in parts[1:]:
            m = re.fullmatch(r"fixed\((.*)\)", part)
            if m is None:
                raise ValueError(
                    f"Unknown pipeline stage: {part!r}. "
                    f"Only fixed(...) is currently supported."
                )
            if fixed_stage is not None:
                raise ValueError("Only one fixed(...) stage is allowed per pipeline.")
            fixed_stage = _parse_fixed_stage(m.group(1).strip())

        return PipelineSpec(stroke_name=stroke_name, fixed_stage=fixed_stage)


def _split_args(args_str: str) -> list[str]:
    """Split comma-separated args respecting nested parentheses."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in args_str:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        parts.append("".join(current).strip())
    return [p for p in parts if p]


def _parse_value(raw: str) -> tuple[float, ...]:
    """Parse ``"0.5"`` → ``(0.5,)`` and ``"(0.5, 0.3, 0.1)"`` → ``(0.5, 0.3, 0.1)``."""
    raw = raw.strip()
    if raw.startswith("(") and raw.endswith(")"):
        return tuple(float(v.strip()) for v in raw[1:-1].split(","))
    return (float(raw),)


def _parse_fixed_stage(args_str: str) -> FixedStage:
    """Parse the comma-separated argument list inside ``fixed(...)``."""
    args = _split_args(args_str)
    if not args:
        raise ValueError("fixed() requires at least one argument.")

    named_values: list[tuple[str, tuple[float, ...]]] = []
    named_free: list[str] = []
    count: tuple[int, int] | None = None
    # Tracks the current parsing phase so ordering violations can be caught.
    # Phases advance monotonically: "nv" → "nf" → "count"
    phase = "nv"

    for arg in args:
        if re.fullmatch(r"\d+", arg):
            _require_phase(phase, before="count", arg=arg)
            k = int(arg)
            if k < 1:
                raise ValueError(f"fixed(): count must be >= 1, got {k}.")
            count = (k, k)
            phase = "count"

        elif re.fullmatch(r"\d+-\d+", arg):
            _require_phase(phase, before="count", arg=arg)
            lo_s, hi_s = arg.split("-")
            lo, hi = int(lo_s), int(hi_s)
            if lo < 1:
                raise ValueError(f"fixed(): range lo must be >= 1, got {lo}.")
            if hi < lo:
                raise ValueError(f"fixed(): range hi must be >= lo, got {lo}-{hi}.")
            count = (lo, hi)
            phase = "count"

        elif "=" in arg:
            m = re.fullmatch(r"(\w+)=(.+)", arg)
            if m is None:
                raise ValueError(f"fixed(): cannot parse argument {arg!r}.")
            slot, raw_value = m.group(1), m.group(2)
            if phase != "nv":
                raise ValueError(
                    f"fixed(): slot=value argument {arg!r} must come before "
                    f"bare slot names and the count argument."
                )
            _check_duplicate(slot, named_values, named_free)
            named_values.append((slot, _parse_value(raw_value)))

        elif re.fullmatch(r"\w+", arg):
            if phase == "count":
                raise ValueError(
                    f"fixed(): bare slot name {arg!r} cannot follow the count argument."
                )
            _check_duplicate(arg, named_values, named_free)
            named_free.append(arg)
            phase = "nf"

        else:
            raise ValueError(f"fixed(): cannot parse argument {arg!r}.")

    return FixedStage(
        named_values=tuple(named_values),
        named_free=tuple(named_free),
        count=count,
    )


def _require_phase(current: str, before: str, arg: str) -> None:
    if current == before:
        raise ValueError(f"fixed(): only one count argument is allowed (got {arg!r}).")


def _check_duplicate(slot: str, named_values: list, named_free: list) -> None:
    if any(s == slot for s, _ in named_values) or slot in named_free:
        raise ValueError(f"fixed(): slot {slot!r} specified more than once.")


# ---------------------------------------------------------------------------
# VariantState: per-variant result of resolving a FixedStage
# ---------------------------------------------------------------------------

@dataclass
class VariantState:
    """Records which slots are fixed and to what values for one variant.

    All examples in a variant's pool share the same ``fixed_slots``.
    """
    fixed_slots: dict[str, StrokeParameter]

    def format_label(self, stroke_name: str, stroke_cls: type[Stroke]) -> str:
        """Fully-resolved pipeline-spec-style label, e.g.
        ``"circle+fixed(radius=0.42, rotation=0.13)"``.

        Slots are emitted in the stroke class's declaration order so the
        string is deterministic.  With no fixed slots the label is just
        ``stroke_name``.
        """
        if not self.fixed_slots:
            return stroke_name
        ordered = [
            (name, self.fixed_slots[name])
            for name in stroke_cls._field_annotations
            if name in self.fixed_slots
        ]
        args = ", ".join(f"{name}={p.to_fixed_arg()}" for name, p in ordered)
        return f"{stroke_name}+fixed({args})"

    def apply_to_stroke(self, stroke: Stroke) -> tuple[Stroke, list[StrokeParameter]]:
        """Return ``(full_stroke, model_params)`` for one pool example.

        ``full_stroke`` has fixed slots overridden with this variant's values —
        use it for rendering.  ``model_params`` has the same length as the
        stroke's full param list, but fixed slots are replaced with ``Null``
        tokens so the model cannot read their values directly.
        """
        cls = type(stroke)
        full_params = {**stroke.params(), **self.fixed_slots}
        full_stroke = cls(**full_params)
        model_params = [
            Null() if name in self.fixed_slots else param
            for name, param in full_params.items()
        ]
        return full_stroke, model_params


# ---------------------------------------------------------------------------
# Variant sampling
# ---------------------------------------------------------------------------

def sample_variant_state(
    stroke_cls: type[Stroke],
    fixed_stage: FixedStage,
    rng: torch.Generator,
) -> VariantState:
    """Resolve a FixedStage into a concrete VariantState.

    Processing order matches the declaration order:
      1. ``named_values`` — slot pinned to an exact value
      2. ``named_free``   — slot pinned to a sampled value
      3. ``count``        — randomly-chosen slots from whatever remains

    Raises ``ValueError`` if a named slot doesn't exist on the stroke class,
    or if the count exceeds the number of remaining unfixed slots.
    """
    field_names = list(stroke_cls._field_annotations.keys())
    field_gens  = stroke_cls._field_gens
    field_types = stroke_cls._field_annotations
    fixed_slots: dict[str, StrokeParameter] = {}

    n_named   = len(fixed_stage.named_values) + len(fixed_stage.named_free)
    count_hi  = fixed_stage.count[1] if fixed_stage.count is not None else 0
    if n_named + count_hi > len(field_names):
        raise ValueError(
            f"Fixed specification would fix up to {n_named + count_hi} slot(s) but "
            f"{stroke_cls.__name__} only has {len(field_names)}."
        )

    for slot, values in fixed_stage.named_values:
        _check_slot(slot, stroke_cls, fixed_slots)
        param_type = field_types[slot]
        try:
            fixed_slots[slot] = param_type.from_values(values)
        except (NotImplementedError, ValueError) as e:
            raise ValueError(f"fixed({slot}={values}): {e}") from e

    for slot in fixed_stage.named_free:
        _check_slot(slot, stroke_cls, fixed_slots)
        fixed_slots[slot] = field_gens[slot].sample(rng)

    if fixed_stage.count is not None:
        lo, hi = fixed_stage.count
        available = [n for n in field_names if n not in fixed_slots]
        if hi > len(available):
            raise ValueError(
                f"fixed(..., {lo}-{hi}): count hi={hi} exceeds the "
                f"{len(available)} remaining unfixed slot(s) in {stroke_cls.__name__}."
            )
        k = int(torch.randint(lo, hi + 1, (1,), generator=rng).item())
        indices = torch.randperm(len(available), generator=rng)[:k].tolist()
        for i in indices:
            name = available[i]
            fixed_slots[name] = field_gens[name].sample(rng)

    return VariantState(fixed_slots=fixed_slots)


def _check_slot(
    slot: str, stroke_cls: type[Stroke], already_fixed: dict[str, StrokeParameter]
) -> None:
    if slot not in stroke_cls._field_annotations:
        raise ValueError(
            f"Slot {slot!r} not found in {stroke_cls.__name__}. "
            f"Available: {list(stroke_cls._field_annotations)}"
        )
    if slot in already_fixed:
        raise ValueError(f"Slot {slot!r} is already fixed by an earlier argument.")
