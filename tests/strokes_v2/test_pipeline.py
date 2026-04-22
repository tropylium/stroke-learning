import pytest
import torch

import src.strokes_v2.strokes  # noqa: F401 — triggers @register decorators
from src.strokes_v2.stroke import get_stroke_class
from src.strokes_v2.stroke_params import Color, Length, Null, Position
from src.strokes_v2.pipeline import (
    FixedStage,
    PipelineSpec,
    VariantState,
    sample_variant_state,
)


def rng(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# Circle: center(Position), fill_color(Color), radius(Length) — 3 slots
Circle = get_stroke_class("circle")


# ---------------------------------------------------------------------------
# PipelineSpec.parse() — stroke name
# ---------------------------------------------------------------------------

def test_parse_stroke_name_only():
    spec = PipelineSpec.parse("circle")
    assert spec.stroke_name == "circle"
    assert spec.fixed_stage is None


def test_parse_stroke_name_with_config():
    spec = PipelineSpec.parse("shape t=square+fixed(1)")
    assert spec.stroke_name == "shape t=square"


def test_parse_whitespace_tolerance():
    spec = PipelineSpec.parse("  circle  +  fixed( radius )  ")
    assert spec.stroke_name == "circle"
    assert spec.fixed_stage.named_free == ("radius",)


# ---------------------------------------------------------------------------
# PipelineSpec.parse() — fixed stage arguments
# ---------------------------------------------------------------------------

def test_parse_named_value():
    spec = PipelineSpec.parse("circle+fixed(radius=0.3)")
    assert spec.fixed_stage == FixedStage(
        named_values=(("radius", (0.3,)),), named_free=(), count=None
    )


def test_parse_named_free():
    spec = PipelineSpec.parse("circle+fixed(radius)")
    assert spec.fixed_stage == FixedStage(
        named_values=(), named_free=("radius",), count=None
    )


def test_parse_count_exact():
    spec = PipelineSpec.parse("circle+fixed(1)")
    assert spec.fixed_stage == FixedStage(named_values=(), named_free=(), count=(1, 1))


def test_parse_count_range():
    spec = PipelineSpec.parse("circle+fixed(1-3)")
    assert spec.fixed_stage == FixedStage(named_values=(), named_free=(), count=(1, 3))


def test_parse_all_three_arg_types():
    spec = PipelineSpec.parse("circle+fixed(radius=0.3, fill_color, 1)")
    assert spec.fixed_stage == FixedStage(
        named_values=(("radius", (0.3,)),),
        named_free=("fill_color",),
        count=(1, 1),
    )


def test_parse_multiple_named_values():
    spec = PipelineSpec.parse("circle+fixed(radius=0.3, fill_color=(0.5, 0.2, 0.1))")
    assert spec.fixed_stage.named_values == (
        ("radius", (0.3,)),
        ("fill_color", (0.5, 0.2, 0.1)),
    )


def test_parse_tuple_value_position():
    spec = PipelineSpec.parse("circle+fixed(center=(0.3, 0.7))")
    assert spec.fixed_stage.named_values == (("center", (0.3, 0.7)),)


def test_parse_multiple_named_free():
    spec = PipelineSpec.parse("circle+fixed(radius, fill_color)")
    assert spec.fixed_stage.named_free == ("radius", "fill_color")


# ---------------------------------------------------------------------------
# PipelineSpec.parse() — ordering errors
# ---------------------------------------------------------------------------

def test_parse_named_free_before_named_value_raises():
    with pytest.raises(ValueError, match="must come before"):
        PipelineSpec.parse("circle+fixed(radius, fill_color=0.5)")


def test_parse_count_before_named_raises():
    with pytest.raises(ValueError, match="cannot follow the count"):
        PipelineSpec.parse("circle+fixed(1, radius)")


def test_parse_count_before_named_value_raises():
    with pytest.raises(ValueError, match="must come before"):
        PipelineSpec.parse("circle+fixed(1, radius=0.5)")


def test_parse_two_count_args_raises():
    with pytest.raises(ValueError, match="only one count"):
        PipelineSpec.parse("circle+fixed(1, 2)")


def test_parse_duplicate_slot_named_value_raises():
    with pytest.raises(ValueError, match="more than once"):
        PipelineSpec.parse("circle+fixed(radius=0.3, radius=0.5)")


def test_parse_duplicate_slot_named_free_raises():
    with pytest.raises(ValueError, match="more than once"):
        PipelineSpec.parse("circle+fixed(radius, radius)")


def test_parse_duplicate_across_named_value_and_free_raises():
    with pytest.raises(ValueError, match="more than once"):
        PipelineSpec.parse("circle+fixed(radius=0.3, radius)")


def test_parse_empty_fixed_raises():
    with pytest.raises(ValueError, match="at least one"):
        PipelineSpec.parse("circle+fixed()")


def test_parse_multiple_fixed_stages_raises():
    with pytest.raises(ValueError, match="Only one fixed"):
        PipelineSpec.parse("circle+fixed(1)+fixed(2)")


def test_parse_unknown_stage_raises():
    with pytest.raises(ValueError, match="Unknown pipeline stage"):
        PipelineSpec.parse("circle+permute")


def test_parse_count_lo_zero_raises():
    with pytest.raises(ValueError, match="must be >= 1"):
        PipelineSpec.parse("circle+fixed(0)")


def test_parse_count_range_hi_lt_lo_raises():
    with pytest.raises(ValueError, match="hi must be >= lo"):
        PipelineSpec.parse("circle+fixed(3-1)")


def test_parse_empty_name_raises():
    with pytest.raises(ValueError, match="stroke name"):
        PipelineSpec.parse("+fixed(1)")


# ---------------------------------------------------------------------------
# sample_variant_state() — named_values
# ---------------------------------------------------------------------------

def test_named_value_pins_exact_scalar():
    state = sample_variant_state(Circle, FixedStage(
        named_values=(("radius", (0.4,)),), named_free=(), count=None,
    ), rng())
    assert isinstance(state.fixed_slots["radius"], Length)
    assert state.fixed_slots["radius"].value == pytest.approx(0.4)


def test_named_value_pins_exact_position():
    state = sample_variant_state(Circle, FixedStage(
        named_values=(("center", (0.3, 0.7)),), named_free=(), count=None,
    ), rng())
    assert isinstance(state.fixed_slots["center"], Position)
    assert state.fixed_slots["center"].x == pytest.approx(0.3)
    assert state.fixed_slots["center"].y == pytest.approx(0.7)


def test_named_value_pins_exact_color():
    state = sample_variant_state(Circle, FixedStage(
        named_values=(("fill_color", (0.5, 0.2, 0.1)),), named_free=(), count=None,
    ), rng())
    assert isinstance(state.fixed_slots["fill_color"], Color)
    assert state.fixed_slots["fill_color"].r == pytest.approx(0.5)
    assert state.fixed_slots["fill_color"].g == pytest.approx(0.2)
    assert state.fixed_slots["fill_color"].b == pytest.approx(0.1)


def test_named_value_wrong_component_count_raises():
    with pytest.raises(ValueError, match="requires 2 values"):
        sample_variant_state(Circle, FixedStage(
            named_values=(("center", (0.5,)),), named_free=(), count=None,
        ), rng())


def test_named_value_unknown_slot_raises():
    with pytest.raises(ValueError, match="not found"):
        sample_variant_state(Circle, FixedStage(
            named_values=(("nonexistent", (0.5,)),), named_free=(), count=None,
        ), rng())


# ---------------------------------------------------------------------------
# sample_variant_state() — named_free
# ---------------------------------------------------------------------------

def test_named_free_fixes_correct_slot():
    state = sample_variant_state(Circle, FixedStage(
        named_values=(), named_free=("radius",), count=None,
    ), rng())
    assert set(state.fixed_slots) == {"radius"}
    assert isinstance(state.fixed_slots["radius"], Length)


def test_named_free_unknown_slot_raises():
    with pytest.raises(ValueError, match="not found"):
        sample_variant_state(Circle, FixedStage(
            named_values=(), named_free=("nonexistent",), count=None,
        ), rng())


# ---------------------------------------------------------------------------
# sample_variant_state() — count
# ---------------------------------------------------------------------------

def test_count_exact_fixes_correct_number():
    state = sample_variant_state(Circle, FixedStage(
        named_values=(), named_free=(), count=(2, 2),
    ), rng())
    assert len(state.fixed_slots) == 2


def test_count_range_fixes_within_range():
    counts = set()
    for seed in range(50):
        state = sample_variant_state(Circle, FixedStage(
            named_values=(), named_free=(), count=(1, 3),
        ), rng(seed))
        counts.add(len(state.fixed_slots))
    assert counts == {1, 2, 3}


def test_count_operates_on_remaining_after_named():
    # Circle has 3 slots; fix radius by name, then fix 1 more
    state = sample_variant_state(Circle, FixedStage(
        named_values=(), named_free=("radius",), count=(1, 1),
    ), rng())
    assert len(state.fixed_slots) == 2
    assert "radius" in state.fixed_slots


def test_count_exceeds_remaining_raises():
    # 1 slot named + count hi 3 = 4 total, but Circle only has 3
    with pytest.raises(ValueError, match="only has 3"):
        sample_variant_state(Circle, FixedStage(
            named_values=(), named_free=("radius",), count=(3, 3),
        ), rng())


def test_total_fixed_exceeds_stroke_slots_raises():
    # count alone exceeds total slots
    with pytest.raises(ValueError, match="only has 3"):
        sample_variant_state(Circle, FixedStage(
            named_values=(), named_free=(), count=(4, 4),
        ), rng())


# ---------------------------------------------------------------------------
# sample_variant_state() — determinism
# ---------------------------------------------------------------------------

def test_same_seed_same_state():
    stage = FixedStage(named_values=(), named_free=("radius",), count=None)
    s1 = sample_variant_state(Circle, stage, rng(42))
    s2 = sample_variant_state(Circle, stage, rng(42))
    assert torch.allclose(
        s1.fixed_slots["radius"].to_tensor(),
        s2.fixed_slots["radius"].to_tensor(),
    )


def test_different_seeds_different_values():
    stage = FixedStage(named_values=(), named_free=("radius",), count=None)
    s1 = sample_variant_state(Circle, stage, rng(0))
    s2 = sample_variant_state(Circle, stage, rng(1))
    assert not torch.allclose(
        s1.fixed_slots["radius"].to_tensor(),
        s2.fixed_slots["radius"].to_tensor(),
    )


# ---------------------------------------------------------------------------
# VariantState.apply_to_stroke()
# ---------------------------------------------------------------------------

def _circle(**kwargs):
    defaults = dict(center=Position(0.5, 0.5), fill_color=Color(1.0, 0.0, 0.0), radius=Length(0.2))
    return Circle(**{**defaults, **kwargs})


def test_apply_overrides_fixed_slot():
    state = VariantState(fixed_slots={"radius": Length(0.99)})
    full_stroke, _ = state.apply_to_stroke(_circle(radius=Length(0.1)))
    assert full_stroke.params()["radius"].value == pytest.approx(0.99)


def test_apply_preserves_unfixed_slots():
    state = VariantState(fixed_slots={"radius": Length(0.99)})
    full_stroke, _ = state.apply_to_stroke(_circle(center=Position(0.3, 0.7)))
    assert full_stroke.params()["center"].x == pytest.approx(0.3)
    assert full_stroke.params()["center"].y == pytest.approx(0.7)


def test_apply_nulls_fixed_slot():
    state = VariantState(fixed_slots={"radius": Length(0.5)})
    _, model_params = state.apply_to_stroke(_circle())
    assert len(model_params) == 3
    assert isinstance(model_params[2], Null)


def test_apply_preserves_unfixed_params():
    state = VariantState(fixed_slots={"fill_color": Color(0.0, 0.0, 0.0)})
    _, model_params = state.apply_to_stroke(_circle())
    assert isinstance(model_params[0], Position)
    assert isinstance(model_params[1], Null)
    assert isinstance(model_params[2], Length)


def test_apply_no_fixed_returns_all_unchanged():
    _, model_params = VariantState(fixed_slots={}).apply_to_stroke(_circle())
    assert len(model_params) == 3
    assert not any(isinstance(p, Null) for p in model_params)


def test_apply_all_fixed_returns_all_null():
    state = VariantState(fixed_slots={
        "center": Position(0.5, 0.5),
        "fill_color": Color(0.0, 0.0, 1.0),
        "radius": Length(0.3),
    })
    _, model_params = state.apply_to_stroke(_circle())
    assert len(model_params) == 3
    assert all(isinstance(p, Null) for p in model_params)


# ---------------------------------------------------------------------------
# PipelineSpec.implies_single_variant
# ---------------------------------------------------------------------------

def test_implies_single_variant_all_named_values():
    assert PipelineSpec.parse("circle+fixed(radius=0.5)").implies_single_variant


def test_implies_single_variant_multiple_exact():
    assert PipelineSpec.parse("circle+fixed(radius=0.5, center_x=0.3)").implies_single_variant


def test_not_single_variant_free_slot():
    assert not PipelineSpec.parse("circle+fixed(radius)").implies_single_variant


def test_not_single_variant_count():
    assert not PipelineSpec.parse("circle+fixed(1)").implies_single_variant


def test_not_single_variant_mixed():
    assert not PipelineSpec.parse("circle+fixed(radius=0.5, center_x)").implies_single_variant


def test_single_variant_no_fixed():
    assert PipelineSpec.parse("circle").implies_single_variant
