from typing import Literal

import torch
import torch.nn as nn

from ..stroke_embedder import (StrokeEmbedder, StrokeEmbedderConfig,
                               register_stroke_embedder)


class NaiveEmbedderConfig(StrokeEmbedderConfig):
    type: Literal["naive"] = "naive"


@register_stroke_embedder("naive")
class NaiveEmbedder(StrokeEmbedder[NaiveEmbedderConfig]):
    """
    Flat-vector stroke embedder that mirrors the old stroke_rendering approach.

    Drops the type-label column, flattens all data values into a single vector
    (num_params * 3,), then applies one linear layer to embedding_dim.

    This is intentionally the simplest possible embedder.
    """

    def __init__(self, config: NaiveEmbedderConfig):
        super().__init__(config)
        self.proj = nn.Linear(config.num_stroke_params * 3, config.embedding_dim)

    def forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        # stroke_params: (B, num_params, 4)

        # return torch.cat([stroke_params[:, 0, 1:3], stroke_params[:, 1, 1:4], stroke_params[:, 2, 1:2], stroke_params[:, 3, 1:2]], dim=1)
        # drop the type-label column (col 0), flatten the 3 data columns
        x = stroke_params[:, :, 1:].reshape(stroke_params.shape[0], -1)  # (B, num_params * 3)
        return self.proj(x)  # (B, embedding_dim)
