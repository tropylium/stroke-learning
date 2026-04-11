import math
from typing import Literal, NamedTuple, override

import torch
import torch.nn as nn

from ..stroke_embedder import (StrokeEmbedder, StrokeEmbedderConfig,
                               register_stroke_embedder)
from ..stroke_params import Angle, Color, Length, Position, Special

class _TypeSpec(NamedTuple):
    num_slots_attr: str  # FourierEmbedderConfig attribute name for the slot count
    data_dims: int       # number of data scalars per parameter of this type
    base_freq: float     # Fourier base frequency: π for non-periodic, 2π for Angle


_TYPE_SPECS: dict[int, _TypeSpec] = {
    Position.TYPE_LABEL: _TypeSpec("num_position_params", 2, math.pi),
    Color.TYPE_LABEL:    _TypeSpec("num_color_params",    3, math.pi),
    Length.TYPE_LABEL:   _TypeSpec("num_length_params",   1, math.pi),
    Angle.TYPE_LABEL:    _TypeSpec("num_angle_params",    1, 2 * math.pi),
    Special.TYPE_LABEL:  _TypeSpec("num_special_params",  1, math.pi),
}


def _fourier_encode(x: torch.Tensor, num_freqs: int, base_freq: float) -> torch.Tensor:
    """Multi-scale Fourier encoding of the last dimension of x.

    Maps each scalar v to:
        [sin(b * v), cos(b * v), sin(2b * v), cos(2b * v), ..., sin(2^{L-1} b v), cos(2^{L-1} b v)]
    where b = base_freq.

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


class FourierEmbedderConfig(StrokeEmbedderConfig):
    """
    Configuration for FourierEmbedder.

    Same slot-based layout as NaiveEmbedder, but each scalar is expanded to a
    multi-scale Fourier encoding of 2*num_freqs dimensions.  Total flat_dim:

        flat_dim = (2*2*F)*num_position_params   (x, y → 2F each)
                 + (3*2*F)*num_color_params       (r, g, b → 2F each)
                 + (1*2*F)*num_length_params      (v → 2F)
                 + (1*2*F)*num_angle_params       (θ → 2F)
                 + (1*2*F)*num_special_params     (v → 2F)

    where F = num_freqs. The base frequency differs by type:
      - Position, Color, Length, Special: base=π  (half-cycle; v=0 and v=1 differ)
      - Angle:                            base=2π (full cycle; v=0 and v=1 are identical,
                                                   correctly encoding circular rotation)
    """
    model_config = {"extra": "ignore"}

    type: Literal["fourier"] = "fourier"
    num_position_params: int = 3
    num_color_params: int = 2
    num_length_params: int = 2
    num_angle_params: int = 1
    num_special_params: int = 2
    num_freqs: int = 4
    proj_dim: int | None = None

    def flat_dim(self) -> int:
        """Dimension of the Fourier-expanded flat vector before optional projection."""
        F = self.num_freqs
        return (
            4 * F * self.num_position_params
            + 6 * F * self.num_color_params
            + 2 * F * self.num_length_params
            + 2 * F * self.num_angle_params
            + 2 * F * self.num_special_params
        )


@register_stroke_embedder("fourier")
class FourierEmbedder(StrokeEmbedder[FourierEmbedderConfig]):
    """
    Type-partitioned Fourier stroke embedder.

    Shares the slot-based layout and scatter logic of NaiveEmbedder, but
    replaces each raw scalar with its multi-scale Fourier encoding. The base
    frequency used for encoding depends on the parameter type:

      - Position, Color, Length, Special: base=π
        A half-cycle over [0, 1] means v=0 and v=1 produce distinct vectors
        (cos(0)=1 vs cos(π)=-1), so all non-periodic values are distinguishable.
      - Angle: base=2π
        A full cycle over [0, 1] means θ=0 and θ=1 map to identical vectors,
        correctly representing the circular/periodic nature of rotation.

    Unused slots (fewer stroke params than allocated slots) are filled with zeros.
    This is unambiguous because _fourier_encode(0) has non-zero cos terms, so a
    zero vector uniquely signals "no parameter here".
    """

    def __init__(self, config: FourierEmbedderConfig):
        super().__init__(config)
        self.config = config
        self.proj = (
            nn.Linear(config.flat_dim(), config.proj_dim)
            if config.proj_dim is not None
            else None
        )

    @override
    def embedding_dim(self) -> int:
        return self.config.proj_dim if self.proj is not None else self.config.flat_dim()

    @override
    def num_tokens(self) -> int:
        return 1

    def forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """
        Args:
            stroke_params: (B, num_params, 4) — structured stroke parameter tensor
        Returns:
            (B, 1, embedding_dim) — Fourier-encoded flat vector, optionally projected
        Raises:
            ValueError: if any sample contains more params of a type than the
                        configured slot count for that type.
        """
        B, num_params, _ = stroke_params.shape
        device = stroke_params.device
        dtype = stroke_params.dtype
        F = self.config.num_freqs

        type_labels = stroke_params[:, :, 0].long()  # (B, num_params)
        data = stroke_params[:, :, 1:]               # (B, num_params, 3)

        output = torch.zeros(B, self.config.flat_dim(), device=device, dtype=dtype)

        offset = 0
        for type_label, spec in _TYPE_SPECS.items():
            num_slots = getattr(self.config, spec.num_slots_attr)

            mask = type_labels == type_label   # (B, num_params)
            counts = mask.sum(dim=1)           # (B,)

            if (counts > num_slots).any():
                max_count = counts.max().item()
                raise ValueError(
                    f"Param type {type_label} ({spec.num_slots_attr}): "
                    f"found up to {max_count} param(s) in a batch item but only "
                    f"{num_slots} slot(s) are allocated. "
                    f"Increase {spec.num_slots_attr} in the config."
                )

            if num_slots == 0:
                continue

            # Within-type slot index (same logic as NaiveEmbedder)
            slot_idx = mask.long().cumsum(dim=1) - 1          # (B, num_params)
            slot_idx_clamped = slot_idx.clamp(min=0)

            valid_data = data[:, :, :spec.data_dims] * mask.unsqueeze(-1)  # (B, num_params, data_dims)

            slot_idx_exp = slot_idx_clamped.unsqueeze(-1).expand(B, num_params, spec.data_dims)
            slot_data = torch.zeros(B, num_slots, spec.data_dims, device=device, dtype=dtype)
            slot_data.scatter_add_(1, slot_idx_exp, valid_data)

            # Identify unused slots: (B, num_slots)
            slot_range = torch.arange(num_slots, device=device).unsqueeze(0)
            unfilled = slot_range >= counts.unsqueeze(1)

            # Fourier encode: (B, num_slots, data_dims) → (B, num_slots, data_dims * 2 * F)
            encoded = _fourier_encode(slot_data, F, spec.base_freq)

            # Zero out unused slots — fourier_encode(0) ≠ 0 (cos terms = 1)
            encoded = encoded.masked_fill(unfilled.unsqueeze(-1), 0.0)

            out_dims = spec.data_dims * 2 * F
            output[:, offset : offset + num_slots * out_dims] = encoded.reshape(
                B, num_slots * out_dims
            )
            offset += num_slots * out_dims

        if self.proj is not None:
            output = self.proj(output)

        return output.unsqueeze(1)
