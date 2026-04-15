import pytest
import torch

from src.strokes_v2.stroke_embedders.naive import NaiveEmbedder, NaiveEmbedderConfig
from src.strokes_v2.stroke_params import Angle, Color, Length, Null, Position, Special

# Register stroke embedders so the module is importable
import src.strokes_v2.stroke_embedders  # noqa: F401


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def params(*stroke_params) -> torch.Tensor:
    """Stack StrokeParameter instances into a (1, N, 4) tensor."""
    return torch.stack([p.to_tensor() for p in stroke_params]).unsqueeze(0)


def make_embedder(**kwargs) -> NaiveEmbedder:
    cfg = NaiveEmbedderConfig(
        num_position_params=kwargs.get("num_position_params", 2),
        num_color_params=kwargs.get("num_color_params", 2),
        num_length_params=kwargs.get("num_length_params", 2),
        num_angle_params=kwargs.get("num_angle_params", 0),
        num_special_params=kwargs.get("num_special_params", 0),
        padding_value=kwargs.get("padding_value", -1.0),
        proj_dim=kwargs.get("proj_dim", None),
    )
    return NaiveEmbedder(cfg)


PAD = -1.0  # default padding_value


# ---------------------------------------------------------------------------
# flat_dim calculation
# ---------------------------------------------------------------------------

def test_flat_dim():
    cfg = NaiveEmbedderConfig(
        num_position_params=1,
        num_color_params=1,
        num_length_params=1,
        num_angle_params=0,
        num_special_params=0,
    )
    # 2*1 + 3*1 + 1*1 = 6
    assert cfg.flat_dim() == 6


def test_embedding_dim_no_proj():
    emb = make_embedder(num_position_params=1, num_color_params=1, num_length_params=1)
    assert emb.embedding_dim() == 6  # 2 + 3 + 1


def test_embedding_dim_with_proj():
    emb = make_embedder(proj_dim=32)
    assert emb.embedding_dim() == 32


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------

def test_output_shape_no_proj():
    emb = make_embedder()
    out = emb(params(Position(0.1, 0.2)))
    # flat_dim = 2*2 + 3*2 + 1*2 = 12; NaiveEmbedder produces 1 token → (B, 1, flat_dim)
    assert out.shape == (1, 1, 12)


def test_output_shape_with_proj():
    emb = make_embedder(proj_dim=32)
    out = emb(params(Position(0.1, 0.2)))
    assert out.shape == (1, 1, 32)


# ---------------------------------------------------------------------------
# Circle layout (pos, col, len in sequence order)
# ---------------------------------------------------------------------------

def test_circle_slot_values():
    """Circle params in sequence order are placed in the correct slots."""
    emb = make_embedder()
    out = emb(params(
        Position(0.1, 0.2),
        Color(0.5, 0.6, 0.7),
        Length(0.3),
    ))
    # flat layout: [pos0.x, pos0.y, pos1.x, pos1.y, col0.r, col0.g, col0.b, col1.r, col1.g, col1.b, len0, len1]
    expected = torch.tensor([[0.1, 0.2, PAD, PAD, 0.5, 0.6, 0.7, PAD, PAD, PAD, 0.3, PAD]])
    assert torch.allclose(out, expected)


# ---------------------------------------------------------------------------
# Interleaved types: within-group ordering preserved
# ---------------------------------------------------------------------------

def test_interleaved_types_group_ordering():
    """[pos1, col1, pos2, col2] → slots (pos1, pos2), (col1, col2)."""
    emb = make_embedder()
    out = emb(params(
        Position(0.1, 0.2),     # pos1
        Color(0.9, 0.8, 0.7),   # col1
        Position(0.3, 0.4),     # pos2
        Color(0.6, 0.5, 0.4),   # col2
    ))
    expected = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, PAD, PAD]])
    assert torch.allclose(out, expected)


# ---------------------------------------------------------------------------
# Null params
# ---------------------------------------------------------------------------

def test_null_params_skipped():
    """Null params are ignored and don't occupy any slot."""
    emb = make_embedder()
    out = emb(params(Null(), Position(0.5, 0.5), Null()))
    expected = torch.tensor([[0.5, 0.5, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD]])
    assert torch.allclose(out, expected)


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
    emb = make_embedder()
    single = params(Position(0.2, 0.3), Color(0.4, 0.5, 0.6))
    batch = single.expand(4, -1, -1)
    out = emb(batch)
    for i in range(1, 4):
        assert torch.allclose(out[0], out[i])


# ---------------------------------------------------------------------------
# Angle and Special slots
# ---------------------------------------------------------------------------

def test_angle_slot_values():
    """Angle param lands in the correct slot after position/color/length groups."""
    emb = make_embedder(num_angle_params=2, num_special_params=0)
    out = emb(params(Angle(0.25)))
    # flat layout: 4 (pos) + 6 (col) + 2 (len) + 2 (ang) = 14
    # ang slot 0 = 0.25, ang slot 1 = padding
    expected = torch.tensor([[PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, 0.25, PAD]])
    assert torch.allclose(out, expected)


def test_special_slot_values():
    """Special param lands in the correct slot after all other groups."""
    emb = make_embedder(num_angle_params=0, num_special_params=2)
    out = emb(params(Special(0.9)))
    # flat layout: 4 (pos) + 6 (col) + 2 (len) + 2 (spc) = 14
    # spc slot 0 = 0.9, spc slot 1 = padding
    expected = torch.tensor([[PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, 0.9, PAD]])
    assert torch.allclose(out, expected)


def test_all_types_together():
    """All five param types in a single stroke land in the correct slots."""
    emb = make_embedder(num_angle_params=1, num_special_params=1)
    out = emb(params(
        Position(0.1, 0.2),
        Color(0.3, 0.4, 0.5),
        Length(0.6),
        Angle(0.7),
        Special(0.8),
    ))
    # flat layout: 4 (pos) + 6 (col) + 2 (len) + 1 (ang) + 1 (spc) = 14
    expected = torch.tensor([[
        0.1, 0.2, PAD, PAD,        # pos slot 0 filled, slot 1 padded
        0.3, 0.4, 0.5, PAD, PAD, PAD,  # col slot 0 filled, slot 1 padded
        0.6, PAD,                  # len slot 0 filled, slot 1 padded
        0.7,                       # ang slot 0
        0.8,                       # spc slot 0
    ]])
    assert torch.allclose(out, expected)


# ---------------------------------------------------------------------------
# Custom padding value
# ---------------------------------------------------------------------------

def test_custom_padding_value():
    """Unused slots use the configured padding_value."""
    emb = make_embedder(padding_value=0.0, num_length_params=2)
    out = emb(params(Length(0.5)))
    # flat layout: 4 (pos) + 6 (col) + 2 (len) = 12
    expected = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0]])
    assert torch.allclose(out, expected)
