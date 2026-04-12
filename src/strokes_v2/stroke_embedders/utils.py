"""Shared utilities for Fourier-based stroke embedders."""
import math
from typing import NamedTuple

import torch

from ..stroke_params import Angle, Color, Length, Position, Special


class TypeSpec(NamedTuple):
    num_slots_attr: str  # config attribute name for slot count (used by FourierEmbedder)
    data_dims: int       # number of data scalars per parameter of this type
    base_freq: float     # Fourier base frequency: π for non-periodic, 2π for Angle


# Maps TYPE_LABEL → TypeSpec for all non-Null parameter types.
TYPE_SPECS: dict[int, TypeSpec] = {
    Position.TYPE_LABEL: TypeSpec("num_position_params", 2, math.pi),
    Color.TYPE_LABEL:    TypeSpec("num_color_params",    3, math.pi),
    Length.TYPE_LABEL:   TypeSpec("num_length_params",   1, math.pi),
    Angle.TYPE_LABEL:    TypeSpec("num_angle_params",    1, 2 * math.pi),
    Special.TYPE_LABEL:  TypeSpec("num_special_params",  1, math.pi),
}


def fourier_encode(x: torch.Tensor, num_freqs: int, base_freq: float) -> torch.Tensor:
    """Multi-scale Fourier encoding of the last dimension of x.

    Maps each scalar v to:
        [sin(b·v), cos(b·v), sin(2b·v), cos(2b·v), …, sin(2^{L-1}·b·v), cos(2^{L-1}·b·v)]
    where b = base_freq and L = num_freqs.

    Callers choose base_freq based on the semantic type of the parameter:
      - Non-periodic types (Position, Color, Length, Special): base_freq=π
        A half-cycle spans [0, 1], so v=0 and v=1 map to different vectors
        (cos(0)=1 vs cos(π)=-1).
      - Angle: base_freq=2π
        A full cycle spans [0, 1], so v=0 and v=1 map to identical vectors,
        correctly encoding the circular/periodic nature of rotation.

    Args:
        x:         (..., d) tensor of values, typically in [0, 1].
        num_freqs: number of frequency bands L.
        base_freq: base angular frequency; use math.pi for non-periodic params
                   and 2*math.pi for circular (angle) params.

    Returns:
        (..., d * 2 * num_freqs) tensor.
    """
    freqs = (2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype)) * base_freq
    args = x.unsqueeze(-1) * freqs          # (..., d, num_freqs)
    encoded = torch.cat(
        [torch.sin(args), torch.cos(args)], dim=-1
    )                                        # (..., d, 2*num_freqs)
    return encoded.flatten(-2)               # (..., d * 2 * num_freqs)
