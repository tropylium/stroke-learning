import pytest
import torch

import src.strokes_v2.augments  # noqa: F401 — triggers register_augment("pad")
from src.strokes_v2.augment import build_augment
from src.strokes_v2.augments.pad import Pad, PadConfig
from src.strokes_v2.stroke_params import (
    Angle, Color, Length, Null, Position, Special,
    list_to_tensor, tensor_to_list,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pad(max_length: int) -> Pad:
    return Pad(PadConfig(max_length=max_length))


def plist(*params) -> list:
    """Shorthand to build a list of StrokeParameter instances."""
    return list(params)


# ---------------------------------------------------------------------------
# forward()
# ---------------------------------------------------------------------------

def test_forward_pads_to_max_length():
    pad = make_pad(5)
    inp = plist(Position(0.1, 0.2), Color(1.0, 0.0, 0.0))
    out = pad.forward(inp)
    assert len(out) == 5
    assert all(isinstance(p, Null) for p in out[2:])


def test_forward_preserves_original_params():
    pad = make_pad(4)
    inp = plist(Length(0.5), Angle(0.25))
    out = pad.forward(inp)
    assert out[0] == inp[0]
    assert out[1] == inp[1]


def test_forward_exact_length_no_padding():
    pad = make_pad(3)
    inp = plist(Position(0.0, 0.0), Color(0.5, 0.5, 0.5), Special(0.9))
    out = pad.forward(inp)
    assert len(out) == 3
    assert not any(isinstance(p, Null) for p in out)


def test_forward_raises_if_input_too_long():
    pad = make_pad(2)
    inp = plist(Position(0.0, 0.0), Color(1.0, 0.0, 0.0), Length(0.5))
    with pytest.raises(ValueError, match="exceeds max_length"):
        pad.forward(inp)


# ---------------------------------------------------------------------------
# inverse()
# ---------------------------------------------------------------------------

def test_inverse_removes_nulls():
    pad = make_pad(5)
    inp = plist(Position(0.3, 0.7), Color(0.0, 1.0, 0.0))
    roundtripped = pad.inverse(pad.forward(inp))
    assert len(roundtripped) == 2
    assert not any(isinstance(p, Null) for p in roundtripped)


def test_inverse_roundtrip_preserves_values():
    pad = make_pad(6)
    inp = plist(
        Position(0.1, 0.9),
        Color(0.2, 0.4, 0.6),
        Length(0.75),
        Angle(0.5),
        Special(0.0),
    )
    out = pad.inverse(pad.forward(inp))
    assert len(out) == len(inp)
    for original, recovered in zip(inp, out):
        assert torch.allclose(original.to_tensor(), recovered.to_tensor())


def test_inverse_empty_after_full_null_list():
    pad = make_pad(3)
    all_nulls = plist(Null(), Null(), Null())
    assert pad.inverse(all_nulls) == []


# ---------------------------------------------------------------------------
# tensor_forward()
# ---------------------------------------------------------------------------

def test_tensor_forward_shape():
    pad = make_pad(6)
    # Both batch items have the same list length (required by list_to_tensor)
    inp = list_to_tensor([
        plist(Position(0.0, 0.0), Color(1.0, 0.0, 0.0)),
        plist(Length(0.5), Angle(0.25)),
    ])  # (2, 2, 4)
    result = pad.tensor_forward(inp)
    assert result.shape == (2, 6, 4)


def test_tensor_forward_padding_is_zero():
    pad = make_pad(5)
    inp = list_to_tensor([plist(Position(0.1, 0.2))])  # (1, 1, 4)
    result = pad.tensor_forward(inp)
    assert result.shape == (1, 5, 4)
    assert torch.all(result[:, 1:, :] == 0)


def test_tensor_forward_raises_if_too_long():
    pad = make_pad(2)
    inp = torch.zeros(1, 5, 4)
    with pytest.raises(ValueError, match="exceeds max_length"):
        pad.tensor_forward(inp)


def test_tensor_forward_matches_list_forward():
    pad = make_pad(5)
    # list_to_tensor requires equal-length lists — use 2 params each
    batch = [
        plist(Position(0.1, 0.2), Color(0.5, 0.5, 0.5)),
        plist(Length(0.3), Angle(0.7)),
    ]
    tensor_inp = list_to_tensor(batch)
    tensor_result = pad.tensor_forward(tensor_inp)
    list_result = list_to_tensor([pad.forward(b) for b in batch])
    assert torch.allclose(tensor_result, list_result)


# ---------------------------------------------------------------------------
# tensor_inverse()
# ---------------------------------------------------------------------------

def test_tensor_inverse_roundtrip():
    pad = make_pad(6)
    # Both items have the same length (3) so list_to_tensor works
    batch = [
        plist(Position(0.1, 0.2), Color(0.5, 0.5, 0.5), Length(0.3)),
        plist(Angle(0.7), Special(0.0), Position(0.9, 0.1)),
    ]
    tensor_inp = list_to_tensor(batch)
    padded = pad.tensor_forward(tensor_inp)
    recovered = pad.tensor_inverse(padded)
    assert recovered.shape == (2, 3, 4)
    assert torch.allclose(recovered, tensor_inp)


def test_tensor_inverse_trims_to_max_live_length():
    """Batch items with different live lengths are trimmed to the longest."""
    pad = make_pad(5)
    # Build a padded (2, 5, 4) tensor manually: item 0 has 1 live param,
    # item 1 has 3 live params. Construct by padding each item separately
    # then stacking (bypassing list_to_tensor's equal-length requirement).
    row_short = list_to_tensor([plist(Position(0.0, 0.0))])         # (1, 1, 4)
    row_long  = list_to_tensor([plist(Length(0.5), Angle(0.25), Special(0.9))])  # (1, 3, 4)
    padded = torch.cat([
        pad.tensor_forward(row_short),
        pad.tensor_forward(row_long),
    ], dim=0)  # (2, 5, 4)
    recovered = pad.tensor_inverse(padded)
    assert recovered.shape == (2, 3, 4)


# ---------------------------------------------------------------------------
# Registry / build_augment
# ---------------------------------------------------------------------------

def test_build_augment_pad():
    aug = build_augment({"type": "pad", "max_length": 8})
    assert isinstance(aug, Pad)
    assert aug.config.max_length == 8
