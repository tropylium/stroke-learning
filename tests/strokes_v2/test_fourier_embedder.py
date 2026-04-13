import math

import pytest
import torch

# Register all stroke embedders
import src.strokes_v2.stroke_embedders  # noqa: F401
from src.strokes_v2.stroke_embedders.fourier import (FourierEmbedder,
                                                      FourierEmbedderConfig,
                                                      _fourier_encode)
from src.strokes_v2.stroke_params import Angle, Color, Length, Null, Position, Special


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def params(*stroke_params) -> torch.Tensor:
    """Stack StrokeParameter instances into a (1, N, 4) tensor."""
    return torch.stack([p.to_tensor() for p in stroke_params]).unsqueeze(0)


def make_embedder(**kwargs) -> FourierEmbedder:
    cfg = FourierEmbedderConfig(
        num_position_params=kwargs.get("num_position_params", 2),
        num_color_params=kwargs.get("num_color_params", 2),
        num_length_params=kwargs.get("num_length_params", 2),
        num_angle_params=kwargs.get("num_angle_params", 0),
        num_special_params=kwargs.get("num_special_params", 0),
        num_freqs=kwargs.get("num_freqs", 2),
        proj_dim=kwargs.get("proj_dim", None),
    )
    return FourierEmbedder(cfg)


def fe(v: float, num_freqs: int = 2, base_freq: float = math.pi) -> torch.Tensor:
    """Fourier encode a single scalar to a 1D tensor of length 2*num_freqs.

    Mirrors the per-type base_freq convention in FourierEmbedder:
      - non-angle types: base_freq=math.pi (default)
      - angle type:      base_freq=2*math.pi
    """
    return _fourier_encode(torch.tensor([[v]]), num_freqs, base_freq).squeeze()


# ---------------------------------------------------------------------------
# flat_dim calculation
# ---------------------------------------------------------------------------

def test_flat_dim():
    # 4F*1 + 6F*1 + 2F*1 + 0 + 0 = 12F
    cfg = FourierEmbedderConfig(
        num_position_params=1,
        num_color_params=1,
        num_length_params=1,
        num_angle_params=0,
        num_special_params=0,
        num_freqs=3,
    )
    assert cfg.flat_dim() == 12 * 3


def test_flat_dim_all_types():
    # 4F*2 + 6F*1 + 2F*1 + 2F*1 + 2F*1 = (8+6+2+2+2)F = 20F
    cfg = FourierEmbedderConfig(
        num_position_params=2,
        num_color_params=1,
        num_length_params=1,
        num_angle_params=1,
        num_special_params=1,
        num_freqs=4,
    )
    assert cfg.flat_dim() == 20 * 4


# ---------------------------------------------------------------------------
# embedding_dim
# ---------------------------------------------------------------------------

def test_embedding_dim_no_proj():
    emb = make_embedder(num_position_params=1, num_color_params=0,
                        num_length_params=0, num_freqs=2)
    # 4 * 2 * 1 = 8
    assert emb.embedding_dim() == 8


def test_embedding_dim_with_proj():
    emb = make_embedder(proj_dim=64)
    assert emb.embedding_dim() == 64


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------

def test_output_shape_no_proj():
    emb = make_embedder(num_freqs=3)
    out = emb(params(Position(0.1, 0.2)))
    # 4F*2 + 6F*2 + 2F*2 = 24F, F=3 → 72; output is (B, 1, dim) after tokenisation
    assert out.shape == (1, 1, 24 * 3)


def test_output_shape_with_proj():
    emb = make_embedder(proj_dim=32)
    out = emb(params(Position(0.1, 0.2)))
    assert out.shape == (1, 1, 32)


# ---------------------------------------------------------------------------
# Angle periodicity — the key property of this embedder
# ---------------------------------------------------------------------------

def test_angle_periodicity_zero_equals_one():
    """Angle(0.0) and Angle(1.0) must produce identical embeddings (full circle)."""
    emb = make_embedder(num_angle_params=1, num_freqs=4)
    out0 = emb(params(Angle(0.0)))
    out1 = emb(params(Angle(1.0)))
    # sin(2^k * 2π * 1) has small floating-point error; use atol=1e-5
    assert torch.allclose(out0, out1, atol=1e-5), (
        "Angle(0.0) and Angle(1.0) should produce the same Fourier encoding "
        "since the base frequency is 2π (one full cycle over [0, 1])."
    )


def test_angle_quarter_differs_from_zero():
    """Angle(0.25) must be different from Angle(0.0) — sanity check."""
    emb = make_embedder(num_angle_params=1, num_freqs=2)
    out0 = emb(params(Angle(0.0)))
    out25 = emb(params(Angle(0.25)))
    assert not torch.allclose(out0, out25)


def test_angle_half_periodicity():
    """Angle(0.5) and Angle(1.5 mod 1.0 = 0.5) map to same; only testing
    that symmetric angles are properly distinct from zero."""
    emb = make_embedder(num_angle_params=1, num_freqs=2)
    out_half = emb(params(Angle(0.5)))
    out_zero = emb(params(Angle(0.0)))
    # At base freq 2π: sin(π)=0, cos(π)=-1 vs sin(0)=0, cos(0)=1 → different
    assert not torch.allclose(out_half, out_zero)


# ---------------------------------------------------------------------------
# Correct Fourier values in slots
# ---------------------------------------------------------------------------

def test_single_position_values():
    """A single Position slot is Fourier-encoded correctly."""
    emb = make_embedder(num_position_params=1, num_color_params=0,
                        num_length_params=0, num_freqs=2)
    x, y = 0.3, 0.7
    out = emb(params(Position(x, y)))  # (1, 2 * 2F) = (1, 8)
    expected = torch.cat([fe(x), fe(y)]).unsqueeze(0)
    assert torch.allclose(out, expected, atol=1e-6)


def test_single_color_values():
    """A single Color slot is Fourier-encoded correctly."""
    emb = make_embedder(num_position_params=0, num_color_params=1,
                        num_length_params=0, num_freqs=2)
    r, g, b = 0.2, 0.5, 0.9
    out = emb(params(Color(r, g, b)))  # (1, 3 * 2F) = (1, 12)
    expected = torch.cat([fe(r), fe(g), fe(b)]).unsqueeze(0)
    assert torch.allclose(out, expected, atol=1e-6)


def test_single_angle_values():
    """A single Angle slot is Fourier-encoded with base 2π (circular)."""
    emb = make_embedder(num_position_params=0, num_color_params=0,
                        num_length_params=0, num_angle_params=1, num_freqs=2)
    theta = 0.375
    out = emb(params(Angle(theta)))  # (1, 2F) = (1, 4)
    expected = fe(theta, base_freq=2 * math.pi).unsqueeze(0)
    assert torch.allclose(out, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Unused slots are zeros (not fourier_encode(0) = [0, 1, 0, 1, ...])
# ---------------------------------------------------------------------------

def test_unused_slot_is_zero():
    """Second slot in a 2-slot group must be all-zeros when only one param given."""
    F = 2
    emb = make_embedder(num_position_params=2, num_color_params=0,
                        num_length_params=0, num_freqs=F)
    out = emb(params(Position(0.5, 0.5)))  # slot 0 filled, slot 1 unused
    # Each position slot occupies data_dims * 2 * F = 2 * 2 * 2 = 8 floats
    slot_size = 2 * 2 * F  # data_dims=2 for Position
    slot1 = out[0, slot_size:]
    assert torch.allclose(slot1, torch.zeros_like(slot1)), (
        "Unused slots must be zero, not the Fourier encoding of 0.0"
    )


def test_unused_slot_differs_from_fourier_of_zero():
    """Confirm that zeros ≠ fourier_encode(0.0), validating the test above."""
    encoded_zero = fe(0.0, num_freqs=2)
    # fourier_encode(0) = [sin(0), sin(0), cos(0), cos(0)] = [0, 0, 1, 1] — not all-zero
    assert not torch.allclose(encoded_zero, torch.zeros_like(encoded_zero))


# ---------------------------------------------------------------------------
# Interleaved types: within-group ordering preserved
# ---------------------------------------------------------------------------

def test_interleaved_types_group_ordering():
    """[pos1, col1, pos2, col2] → slots (pos1, pos2), (col1, col2) in output."""
    emb = make_embedder(num_position_params=2, num_color_params=2,
                        num_length_params=0, num_freqs=2)
    p1, p2 = Position(0.1, 0.2), Position(0.3, 0.4)
    c1, c2 = Color(0.9, 0.8, 0.7), Color(0.6, 0.5, 0.4)
    out = emb(params(p1, c1, p2, c2))

    expected = torch.cat([
        fe(p1.x), fe(p1.y),        # pos slot 0
        fe(p2.x), fe(p2.y),        # pos slot 1
        fe(c1.r), fe(c1.g), fe(c1.b),  # col slot 0
        fe(c2.r), fe(c2.g), fe(c2.b),  # col slot 1
    ]).unsqueeze(0)
    assert torch.allclose(out, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Null params skipped
# ---------------------------------------------------------------------------

def test_null_params_skipped():
    """Null params do not consume any slot."""
    emb = make_embedder(num_position_params=1, num_color_params=0,
                        num_length_params=0, num_freqs=2)
    out_with_null = emb(params(Null(), Position(0.5, 0.5), Null()))
    out_bare = emb(params(Position(0.5, 0.5)))
    assert torch.allclose(out_with_null, out_bare)


# ---------------------------------------------------------------------------
# Overflow
# ---------------------------------------------------------------------------

def test_overflow_raises():
    """More params of a type than allocated slots → ValueError."""
    emb = make_embedder(num_position_params=1)
    with pytest.raises(ValueError, match="num_position_params"):
        emb(params(Position(0.1, 0.2), Position(0.3, 0.4)))


# ---------------------------------------------------------------------------
# Batch consistency
# ---------------------------------------------------------------------------

def test_batch_consistency():
    """Batch of identical samples produces identical output rows."""
    emb = make_embedder(num_freqs=2)
    single = params(Position(0.2, 0.3), Color(0.4, 0.5, 0.6))
    batch = single.expand(4, -1, -1)
    out = emb(batch)
    for i in range(1, 4):
        assert torch.allclose(out[0], out[i])


# ---------------------------------------------------------------------------
# All types together
# ---------------------------------------------------------------------------

def test_all_types_together():
    """All five param types land in the correct slot with correct Fourier values."""
    F = 2
    emb = make_embedder(
        num_position_params=1,
        num_color_params=1,
        num_length_params=1,
        num_angle_params=1,
        num_special_params=1,
        num_freqs=F,
    )
    pos = Position(0.1, 0.2)
    col = Color(0.3, 0.4, 0.5)
    length = Length(0.6)
    angle = Angle(0.7)
    special = Special(0.8)

    out = emb(params(pos, col, length, angle, special))

    expected = torch.cat([
        fe(pos.x, F), fe(pos.y, F),                                 # position slot 0 (base π)
        fe(col.r, F), fe(col.g, F), fe(col.b, F),                   # color slot 0   (base π)
        fe(length.value, F),                                         # length slot 0  (base π)
        fe(angle.value, F, base_freq=2 * math.pi),                   # angle slot 0   (base 2π)
        fe(special.value, F),                                        # special slot 0 (base π)
    ]).unsqueeze(0)

    assert torch.allclose(out, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# num_freqs affects output
# ---------------------------------------------------------------------------

def test_different_num_freqs_differ():
    """Same input with different num_freqs produces different-shaped outputs."""
    emb2 = make_embedder(num_position_params=1, num_color_params=0,
                         num_length_params=0, num_freqs=2)
    emb4 = make_embedder(num_position_params=1, num_color_params=0,
                         num_length_params=0, num_freqs=4)
    t = params(Position(0.3, 0.7))
    out2 = emb2(t)
    out4 = emb4(t)
    assert out2.shape[2] * 2 == out4.shape[2]
