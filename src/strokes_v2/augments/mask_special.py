"""MaskSpecial augment — replace one parameter with per-scalar Special tokens.

A randomly chosen parameter slot is decomposed into its individual scalar
values, each wrapped in a Special token:

    Position(x=0.2, y=0.3) → [Special(0.2), Special(0.3)]
    Color(r=0.8, g=0.2, b=0.2) → [Special(0.8), Special(0.2), Special(0.2)]
    Length(v=0.15) → [Special(0.15)]

This hides the parameter's TYPE from the model (it only sees Special tokens)
while preserving the scalar VALUES.  The ExampleLearner must use the example
images to infer the semantic role of the hidden scalars.

The augment is invertible: given the Special tokens at positions k..k+n-1 and
the stored masked type, the original StrokeParameter is reconstructed exactly.

Ordering: place before Pad (so Pad absorbs the +n-1 expansion) and before
Permute (so the Special tokens end up at a randomised position, preventing
the model from inferring the masked type from position alone):

    augments:
      - type: mask_special
        num_params: 4       # raw param count before Pad
      - type: pad
        max_length: 6       # = num_params - 1 + max_data_dims (3 for Color)
      - type: permute
        length: 6

The masked type is stored on first forward() / tensor_forward() call so that
inverse() / tensor_inverse() can reconstruct the original parameter.
"""
from typing import Literal, override

import torch
from pydantic import model_validator

from ..augment import Augment, AugmentConfig, register_augment
from ..stroke_params import (
    PARAM_TYPE_BY_LABEL,
    Special,
    StrokeParameter,
)

# Number of meaningful scalar data values per parameter type.
# Maps TYPE_LABEL → number of data slots used (indices 1..n in the (4,) row).
PARAM_NUM_SCALARS: dict[int, int] = {}

# Populated lazily on first import to avoid circular-import issues with
# stroke_params; values come from TYPE_SPECS in stroke_embedders.utils.
def _build_scalar_map() -> dict[int, int]:
    from ..stroke_params import Angle, Color, Length, Null, Position, Special as Sp
    return {
        Null.TYPE_LABEL:     0,
        Position.TYPE_LABEL: 2,
        Color.TYPE_LABEL:    3,
        Length.TYPE_LABEL:   1,
        Angle.TYPE_LABEL:    1,
        Sp.TYPE_LABEL:       1,
    }


class MaskSpecialConfig(AugmentConfig):
    """Configuration for the MaskSpecial augment.

    Args:
        num_params: Number of real (non-Null) parameter slots to choose from.
            Should equal the stroke type's raw parameter count before Pad.
        prob: Probability that masking fires for a given dataset item.
            Decided at construction time from the rng so the decision is
            fixed per item across epochs. Default 1.0 (always mask).
    """
    type: Literal["mask_special"] = "mask_special"
    num_params: int
    prob: float = 1.0

    @model_validator(mode="after")
    def _validate(self):
        if self.num_params < 1:
            raise ValueError(f"num_params must be >= 1, got {self.num_params}.")
        if not (0.0 < self.prob <= 1.0):
            raise ValueError(f"prob must be in (0, 1], got {self.prob}.")
        return self


@register_augment("mask_special")
class MaskSpecial(Augment[MaskSpecialConfig]):
    """Decompose one randomly chosen parameter into per-scalar Special tokens.

    The replacement is lossless: each scalar value is preserved in a
    dedicated Special token.  The only information hidden from the model is
    the original parameter TYPE — it must infer the semantic role from the
    example images via the ExampleLearner.

    forward()  / tensor_forward() : replace slot k with n Special tokens
                                    (sequence length grows by n-1).
    inverse()  / tensor_inverse() : reconstruct the original parameter from
                                    the n Special tokens at k..k+n-1
                                    (sequence length shrinks back by n-1).

    The masked type label is stored after the first forward call and reused
    for all subsequent inverse calls on the same instance.
    """

    def __init__(self, config: MaskSpecialConfig, rng: torch.Generator | None = None):
        super().__init__(config, rng)
        if rng is None:
            raise ValueError("MaskSpecial requires an rng for random slot selection.")

        global PARAM_NUM_SCALARS
        if not PARAM_NUM_SCALARS:
            PARAM_NUM_SCALARS.update(_build_scalar_map())

        # Bernoulli: decide at construction whether this instance masks at all.
        if config.prob >= 1.0:
            self._active = True
        else:
            self._active = bool((torch.rand(1, generator=rng) < config.prob).item())

        # Slot index: drawn regardless so the rng state advances consistently.
        self._k: int = int(torch.randint(config.num_params, (1,), generator=rng).item())

        # Set after first forward call; required by inverse.
        self._masked_type: int | None = None

    # ------------------------------------------------------------------
    # list-based interface
    # ------------------------------------------------------------------

    @override
    def forward(self, stroke_params: list[StrokeParameter]) -> list[StrokeParameter]:
        if not self._active:
            return list(stroke_params)
        if self._k >= len(stroke_params):
            raise ValueError(
                f"MaskSpecial.forward(): slot {self._k} out of range "
                f"for input length {len(stroke_params)}."
            )
        param = stroke_params[self._k]
        row = param.to_tensor()   # [type_label, d0, d1, d2]
        type_label = int(row[0].item())
        n = PARAM_NUM_SCALARS[type_label]
        self._masked_type = type_label

        specials = [Special(row[1 + i].item()) for i in range(n)]
        return stroke_params[: self._k] + specials + stroke_params[self._k + 1 :]

    @override
    def inverse(self, stroke_params: list[StrokeParameter]) -> list[StrokeParameter]:
        if not self._active:
            return list(stroke_params)
        if self._masked_type is None:
            raise RuntimeError(
                "MaskSpecial.inverse() called before forward() — masked type unknown."
            )
        n = PARAM_NUM_SCALARS[self._masked_type]
        specials = stroke_params[self._k : self._k + n]

        row = torch.zeros(4)
        row[0] = self._masked_type
        for i, sp in enumerate(specials):
            row[1 + i] = sp.to_tensor()[1]   # Special stores its scalar in data[0]

        original = PARAM_TYPE_BY_LABEL[self._masked_type].from_tensor_row(row)
        return (
            stroke_params[: self._k]
            + [original]
            + stroke_params[self._k + n :]
        )

    # ------------------------------------------------------------------
    # tensor-based interface
    # ------------------------------------------------------------------

    @override
    def tensor_forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """Decompose slot k into n Special tokens.

        Args:
            stroke_params: (B, P, 4)
        Returns:
            (B, P + n - 1, 4)  where n = PARAM_NUM_SCALARS[masked_type]
        """
        if not self._active:
            return stroke_params

        B, P, _ = stroke_params.shape
        if self._k >= P:
            raise ValueError(
                f"MaskSpecial.tensor_forward(): slot {self._k} out of range "
                f"for input with {P} slots."
            )

        # All batch items share the same type at slot k (pre-Permute invariant).
        type_label = int(stroke_params[0, self._k, 0].item())
        n = PARAM_NUM_SCALARS[type_label]
        self._masked_type = type_label

        # Extract the n scalar values from the masked slot: (B, n)
        values = stroke_params[:, self._k, 1 : 1 + n]

        # Build n Special rows per batch item: [Special.TYPE_LABEL, value_i, 0, 0]
        special_tokens = torch.zeros(
            B, n, 4, dtype=stroke_params.dtype, device=stroke_params.device
        )
        special_tokens[:, :, 0] = Special.TYPE_LABEL
        special_tokens[:, :, 1] = values   # each token carries its own scalar

        return torch.cat(
            [stroke_params[:, : self._k], special_tokens, stroke_params[:, self._k + 1 :]],
            dim=1,
        )

    @override
    def tensor_inverse(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """Reconstruct the original parameter from the n Special tokens.

        Args:
            stroke_params: (B, P + n - 1, 4)
        Returns:
            (B, P, 4)
        """
        if not self._active:
            return stroke_params
        if self._masked_type is None:
            raise RuntimeError(
                "MaskSpecial.tensor_inverse() called before tensor_forward() "
                "— masked type unknown."
            )

        B = stroke_params.shape[0]
        n = PARAM_NUM_SCALARS[self._masked_type]

        # Reconstruct the original parameter row: [type_label, v0, v1, v2]
        orig = torch.zeros(
            B, 1, 4, dtype=stroke_params.dtype, device=stroke_params.device
        )
        orig[:, 0, 0] = self._masked_type
        orig[:, 0, 1 : 1 + n] = stroke_params[:, self._k : self._k + n, 1]

        return torch.cat(
            [stroke_params[:, : self._k], orig, stroke_params[:, self._k + n :]],
            dim=1,
        )
