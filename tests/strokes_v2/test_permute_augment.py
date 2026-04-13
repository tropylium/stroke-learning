import pytest
import torch

import src.strokes_v2.augments  # noqa: F401 — triggers register_augment("permute")
from src.strokes_v2.augment import build_augment
from src.strokes_v2.augments.permute import Permute, PermuteConfig
from src.strokes_v2.stroke_params import (
    Angle, Color, Length, Null, Position, Special,
    list_to_tensor,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_permute(permutation: list[int]) -> Permute:
    return Permute(PermuteConfig(permutation=permutation))


def plist(*params) -> list:
    return list(params)


# ---------------------------------------------------------------------------
# PermuteConfig validation
# ---------------------------------------------------------------------------

def test_config_valid_permutation():
    cfg = PermuteConfig(permutation=[2, 0, 1])
    assert cfg.permutation == [2, 0, 1]


def test_config_identity_permutation():
    cfg = PermuteConfig(permutation=[0, 1, 2, 3])
    assert cfg.permutation == [0, 1, 2, 3]


def test_config_rejects_duplicates():
    with pytest.raises(Exception):
        PermuteConfig(permutation=[0, 0, 2])


def test_config_rejects_out_of_range():
    with pytest.raises(Exception):
        PermuteConfig(permutation=[0, 1, 5])


def test_config_rejects_missing_index():
    with pytest.raises(Exception):
        PermuteConfig(permutation=[0, 2, 3])


# ---------------------------------------------------------------------------
# forward()
# ---------------------------------------------------------------------------

def test_forward_reorders_params():
    p = make_permute([2, 0, 1])
    a, b, c = Position(0.1, 0.2), Color(1.0, 0.0, 0.0), Length(0.5)
    out = p.forward(plist(a, b, c))
    assert out == [c, a, b]


def test_forward_identity_permutation():
    p = make_permute([0, 1, 2])
    inp = plist(Position(0.0, 0.0), Angle(0.5), Null())
    assert p.forward(inp) == inp


def test_forward_raises_on_wrong_length():
    p = make_permute([1, 0, 2])
    with pytest.raises(ValueError, match="does not match permutation length"):
        p.forward(plist(Position(0.0, 0.0), Color(1.0, 0.0, 0.0)))


# ---------------------------------------------------------------------------
# inverse()
# ---------------------------------------------------------------------------

def test_inverse_reverses_forward():
    p = make_permute([2, 0, 1])
    inp = plist(Position(0.1, 0.2), Color(1.0, 0.0, 0.0), Length(0.5))
    assert p.inverse(p.forward(inp)) == inp


def test_forward_inverse_roundtrip_values():
    p = make_permute([3, 1, 0, 2])
    inp = plist(Position(0.1, 0.9), Color(0.2, 0.4, 0.6), Length(0.75), Angle(0.5))
    recovered = p.inverse(p.forward(inp))
    for orig, rec in zip(inp, recovered):
        assert torch.allclose(orig.to_tensor(), rec.to_tensor())


def test_inverse_raises_on_wrong_length():
    p = make_permute([1, 0, 2])
    with pytest.raises(ValueError, match="does not match permutation length"):
        p.inverse(plist(Position(0.0, 0.0)))


def test_inverse_forward_also_roundtrips():
    """forward(inverse(x)) == x"""
    p = make_permute([2, 0, 1])
    inp = plist(Length(0.3), Angle(0.7), Special(0.9))
    assert p.forward(p.inverse(inp)) == inp


# ---------------------------------------------------------------------------
# Inverse permutation correctness
# ---------------------------------------------------------------------------

def test_stored_inverse_is_correct():
    """inv_perm[perm[i]] == i for all i."""
    perm = [3, 1, 0, 2]
    p = make_permute(perm)
    for i, pi in enumerate(perm):
        assert p._inv_perm[pi] == i


# ---------------------------------------------------------------------------
# tensor_forward()
# ---------------------------------------------------------------------------

def test_tensor_forward_shape():
    p = make_permute([2, 0, 1])
    inp = torch.rand(4, 3, 4)
    out = p.tensor_forward(inp)
    assert out.shape == (4, 3, 4)


def test_tensor_forward_reorders_correctly():
    p = make_permute([2, 0, 1])
    inp = torch.rand(2, 3, 4)
    out = p.tensor_forward(inp)
    assert torch.allclose(out[:, 0, :], inp[:, 2, :])
    assert torch.allclose(out[:, 1, :], inp[:, 0, :])
    assert torch.allclose(out[:, 2, :], inp[:, 1, :])


def test_tensor_forward_identity():
    p = make_permute([0, 1, 2, 3])
    inp = torch.rand(3, 4, 4)
    assert torch.allclose(p.tensor_forward(inp), inp)


def test_tensor_forward_raises_on_wrong_length():
    p = make_permute([1, 0, 2])
    with pytest.raises(ValueError, match="does not match permutation length"):
        p.tensor_forward(torch.rand(2, 5, 4))


# ---------------------------------------------------------------------------
# tensor_inverse()
# ---------------------------------------------------------------------------

def test_tensor_inverse_roundtrip():
    p = make_permute([3, 1, 0, 2])
    inp = torch.rand(5, 4, 4)
    assert torch.allclose(p.tensor_inverse(p.tensor_forward(inp)), inp)


def test_tensor_forward_inverse_also_roundtrips():
    p = make_permute([2, 0, 1])
    inp = torch.rand(3, 3, 4)
    assert torch.allclose(p.tensor_forward(p.tensor_inverse(inp)), inp)


def test_tensor_inverse_raises_on_wrong_length():
    p = make_permute([1, 0, 2])
    with pytest.raises(ValueError, match="does not match permutation length"):
        p.tensor_inverse(torch.rand(2, 5, 4))


def test_tensor_forward_matches_list_forward():
    """tensor_forward and list-based forward produce the same result."""
    perm = [2, 0, 1]
    p = make_permute(perm)
    batch = [
        plist(Position(0.1, 0.2), Color(0.5, 0.5, 0.5), Length(0.3)),
        plist(Angle(0.7), Special(0.0), Position(0.9, 0.1)),
    ]
    tensor_inp = list_to_tensor(batch)
    tensor_result = p.tensor_forward(tensor_inp)
    list_result = list_to_tensor([p.forward(b) for b in batch])
    assert torch.allclose(tensor_result, list_result)


# ---------------------------------------------------------------------------
# Registry / build_augment
# ---------------------------------------------------------------------------

def test_build_augment_permute():
    aug = build_augment({"type": "permute", "permutation": [1, 2, 0]})
    assert isinstance(aug, Permute)
    assert aug.config.permutation == [1, 2, 0]


# ---------------------------------------------------------------------------
# Permute.random()
# ---------------------------------------------------------------------------

def test_random_returns_permute_instance():
    rng = torch.Generator().manual_seed(0)
    p = Permute.random(4, rng)
    assert isinstance(p, Permute)


def test_random_permutation_has_correct_length():
    rng = torch.Generator().manual_seed(42)
    p = Permute.random(5, rng)
    assert len(p.config.permutation) == 5


def test_random_permutation_is_valid():
    rng = torch.Generator().manual_seed(7)
    p = Permute.random(6, rng)
    assert sorted(p.config.permutation) == list(range(6))


def test_random_is_reproducible_with_same_seed():
    p1 = Permute.random(4, torch.Generator().manual_seed(99))
    p2 = Permute.random(4, torch.Generator().manual_seed(99))
    assert p1.config.permutation == p2.config.permutation


def test_random_different_seeds_give_different_permutations():
    # With high probability two different seeds produce different permutations
    # (for length >= 2 the chance of collision is at most 1/2! = 0.5, and
    # for length 8 it is 1/8! ≈ 0.00025).
    p1 = Permute.random(8, torch.Generator().manual_seed(0))
    p2 = Permute.random(8, torch.Generator().manual_seed(1))
    assert p1.config.permutation != p2.config.permutation


def test_random_roundtrip():
    rng = torch.Generator().manual_seed(123)
    p = Permute.random(4, rng)
    inp = plist(Position(0.1, 0.9), Color(0.2, 0.4, 0.6), Length(0.75), Angle(0.5))
    recovered = p.inverse(p.forward(inp))
    for orig, rec in zip(inp, recovered):
        assert torch.allclose(orig.to_tensor(), rec.to_tensor())


def test_random_tensor_roundtrip():
    rng = torch.Generator().manual_seed(55)
    p = Permute.random(4, rng)
    inp = torch.rand(3, 4, 4)
    assert torch.allclose(p.tensor_inverse(p.tensor_forward(inp)), inp)


def test_random_advances_rng_state():
    """Each call to random() consumes RNG state, producing different results."""
    rng = torch.Generator().manual_seed(0)
    p1 = Permute.random(4, rng)
    p2 = Permute.random(4, rng)
    # Same generator, called twice — permutations should differ (with overwhelming probability)
    assert p1.config.permutation != p2.config.permutation
