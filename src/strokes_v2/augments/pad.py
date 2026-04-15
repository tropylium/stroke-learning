from typing import Literal, override

import torch
from pydantic import model_validator

from ..augment import Augment, AugmentConfig, register_augment
from ..stroke_params import Null, StrokeParameter


class PadConfig(AugmentConfig):
    """Configuration for the Pad augment.

    Args:
        max_length: Total number of parameter slots after padding. Must be
            >= the length of any input list passed to forward().
    """
    type: Literal["pad"] = "pad"
    max_length: int


@register_augment("pad")
class Pad(Augment[PadConfig]):
    """Pad a stroke parameter list to a fixed length with Null entries.

    forward(): appends Null parameters until len(stroke_params) == max_length.
    inverse(): strips all trailing Null entries, restoring the original list.

    Invariant: raw stroke parameter lists contain no Null entries — Null is
    used exclusively as padding.  Therefore inverse() is correct by filtering
    all Nulls, since no legitimate parameter has TYPE_LABEL == Null.TYPE_LABEL.

    Raises:
        ValueError: if forward() receives a list longer than max_length.
    """

    def __init__(self, config: PadConfig, rng: torch.Generator | None = None):
        super().__init__(config, rng)

    @override
    def forward(self, stroke_params: list[StrokeParameter]) -> list[StrokeParameter]:
        n = len(stroke_params)
        if n > self.config.max_length:
            raise ValueError(
                f"Pad.forward(): input length {n} exceeds max_length "
                f"{self.config.max_length}."
            )
        return list(stroke_params) + [Null()] * (self.config.max_length - n)

    @override
    def inverse(self, stroke_params: list[StrokeParameter]) -> list[StrokeParameter]:
        return [p for p in stroke_params if not isinstance(p, Null)]

    @override
    def tensor_forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """Vectorised forward: concatenates a zero block rather than looping.

        Args:
            stroke_params: (B, N, 4)
        Returns:
            (B, max_length, 4)
        """
        B, N, D = stroke_params.shape
        if N > self.config.max_length:
            raise ValueError(
                f"Pad.tensor_forward(): input length {N} exceeds max_length "
                f"{self.config.max_length}."
            )
        pad_len = self.config.max_length - N
        if pad_len == 0:
            return stroke_params
        padding = torch.zeros(B, pad_len, D, dtype=stroke_params.dtype,
                              device=stroke_params.device)
        return torch.cat([stroke_params, padding], dim=1)

    @override
    def tensor_inverse(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """Vectorised inverse: strips trailing zero (Null) rows.

        Determines the un-padded length per batch item by finding the last
        non-Null row, then trims to the maximum un-padded length across the
        batch (so the result is a valid rectangular tensor).

        Args:
            stroke_params: (B, max_length, 4)
        Returns:
            (B, max_original_length, 4)  where max_original_length is the
            maximum non-Null prefix length across the batch.
        """
        null_label = Null.TYPE_LABEL  # 0
        is_null = (stroke_params[:, :, 0].long() == null_label)  # (B, max_length)
        # Length of each item = index of first Null (or max_length if none)
        # argmax on the inverted mask gives the first True position in is_null
        first_null = is_null.long().argmax(dim=1)               # (B,)
        # Items with no Null at all would have argmax=0; fix by checking any
        has_null = is_null.any(dim=1)                            # (B,)
        lengths = torch.where(has_null, first_null,
                              torch.full_like(first_null, stroke_params.shape[1]))
        trim = lengths.max().item()
        return stroke_params[:, :trim, :]
