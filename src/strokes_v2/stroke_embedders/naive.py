from typing import Literal, override

import torch
import torch.nn as nn
from pydantic import model_validator

from ..stroke_embedder import (StrokeEmbedder, StrokeEmbedderConfig,
                               register_stroke_embedder)
from ..stroke_params import Angle, Color, Length, Null, Position, Special


class NaiveEmbedderConfig(StrokeEmbedderConfig):
    """
    Configuration for NaiveEmbedder.

    Allocates a fixed number of slots per parameter type. The total output
    dimension (flat_dim) is fully determined by these slot counts:

        flat_dim = 2*num_position_params   (x, y per slot)
                 + 3*num_color_params      (r, g, b per slot)
                 + 1*num_length_params
                 + 1*num_angle_params
                 + 1*num_special_params

    If proj_dim is set, a learned linear layer projects the flat vector to
    that dimension; otherwise the flat vector is the final embedding.
    """
    model_config = {
        "extra": "ignore"
    }  # tolerate injected fields like num_stroke_params

    type: Literal["naive"] = "naive"
    num_position_params: int = 3
    num_color_params: int = 3
    num_length_params: int = 3
    num_angle_params: int = 3
    num_special_params: int = 3
    padding_value: float = -1.0
    proj_dim: int | None = None

    def flat_dim(self) -> int:
        """Dimension of the type-partitioned flat vector before optional projection."""
        return (
            2 * self.num_position_params
            + 3 * self.num_color_params
            + 1 * self.num_length_params
            + 1 * self.num_angle_params
            + 1 * self.num_special_params
        )


# (type_label, config attribute name for num_slots, data_dims per slot)
_TYPE_SPECS: list[tuple[int, str, int]] = [
    (Position.TYPE_LABEL, "num_position_params", 2),
    (Color.TYPE_LABEL, "num_color_params", 3),
    (Length.TYPE_LABEL, "num_length_params", 1),
    (Angle.TYPE_LABEL, "num_angle_params", 1),
    (Special.TYPE_LABEL, "num_special_params", 1),
]


@register_stroke_embedder("naive")
class NaiveEmbedder(StrokeEmbedder[NaiveEmbedderConfig]):
    """
    Type-partitioned flat-vector stroke embedder.

    Rearranges stroke parameters by semantic type into a fixed-layout vector:

        [pos_0_x, pos_0_y, ..., pos_N_x, pos_N_y,
         col_0_r, col_0_g, col_0_b, ..., col_M_r, col_M_g, col_M_b,
         len_0, ..., ang_0, ..., spc_0, ...]

    where N, M, ... come from the config slot counts.

    Within each type group the original sequence order is preserved. For
    example, stroke_params with layout [pos1, col1, pos2, col2] produces
    output slots (pos1, pos2), (col1, col2) — types are grouped, but their
    relative order within the group matches their order in stroke_params.

    Unused slots (when a stroke has fewer params of a type than allocated)
    are filled with padding_value. Raises ValueError if any sample has more
    params of a type than the allocated slot count (overflow).

    Null-typed params are silently skipped and do not occupy any slot.

    An optional learned linear projection (proj_dim) maps the flat vector to
    a fixed output dimension, useful when a downstream model expects a
    specific embedding size regardless of slot configuration.
    """

    def __init__(self, config: NaiveEmbedderConfig):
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
            (B, 1, embedding_dim) — type-partitioned flat vector, optionally projected
        Raises:
            ValueError: if any sample contains more params of a type than the
                        configured slot count for that type.
        """
        B, num_params, _ = stroke_params.shape
        device = stroke_params.device
        dtype = stroke_params.dtype

        type_labels = stroke_params[:, :, 0].long()  # (B, num_params)
        data = stroke_params[:, :, 1:]  # (B, num_params, 3)

        output = torch.zeros(B, self.config.flat_dim(), device=device, dtype=dtype)

        offset = 0
        for type_label, num_slots_attr, data_dims in _TYPE_SPECS:
            num_slots = getattr(self.config, num_slots_attr)

            mask = type_labels == type_label  # (B, num_params)
            counts = mask.sum(dim=1)  # (B,)

            # Overflow check
            if (counts > num_slots).any():
                max_count = counts.max().item()
                raise ValueError(
                    f"Param type {type_label} ({num_slots_attr}): "
                    f"found up to {max_count} param(s) in a batch item but only "
                    f"{num_slots} slot(s) are allocated. "
                    f"Increase {num_slots_attr} in the config."
                )

            if num_slots == 0:
                continue

            # Within-type slot index for each param position.
            # cumsum over the boolean mask gives a 1-indexed running count;
            # subtracting 1 gives the 0-indexed slot index for matching params
            # and a copy of the previous count (still valid after clamp) for
            # non-matching ones — but those contribute 0 to scatter_add anyway.
            slot_idx = mask.long().cumsum(dim=1) - 1  # (B, num_params)
            slot_idx_clamped = slot_idx.clamp(min=0)  # safe indices for scatter

            # Zero out data for non-matching params so they contribute nothing
            valid_data = data[:, :, :data_dims] * mask.unsqueeze(
                -1
            )  # (B, num_params, data_dims)

            # Scatter into (B, num_slots, data_dims)
            slot_idx_exp = slot_idx_clamped.unsqueeze(-1).expand(
                B, num_params, data_dims
            )
            slot_data = torch.zeros(B, num_slots, data_dims, device=device, dtype=dtype)
            slot_data.scatter_add_(1, slot_idx_exp, valid_data)

            # Fill unused slots (index >= count) with padding_value
            slot_range = torch.arange(num_slots, device=device).unsqueeze(
                0
            )  # (1, num_slots)
            unfilled = slot_range >= counts.unsqueeze(1)  # (B, num_slots)
            slot_data[unfilled] = self.config.padding_value

            output[:, offset : offset + num_slots * data_dims] = slot_data.reshape(
                B, num_slots * data_dims
            )
            offset += num_slots * data_dims

        if self.proj is not None:
            output = self.proj(output)

        return output.unsqueeze(1)
