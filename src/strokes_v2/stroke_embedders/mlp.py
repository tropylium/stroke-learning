from typing import Literal, override

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..stroke_embedder import (
    StrokeEmbedder,
    StrokeEmbedderConfig,
    register_stroke_embedder,
)
from ..stroke_params import PARAM_TYPE_BY_LABEL, Null


class MLPEmbedderConfig(StrokeEmbedderConfig):
    type: Literal["mlp"] = "mlp"
    num_stroke_params: int
    final_dim: int
    hidden_dim: int
    num_layers: int


@register_stroke_embedder("mlp")
class MLPEmbedder(StrokeEmbedder[MLPEmbedderConfig]):
    def __init__(self, config: MLPEmbedderConfig):
        super().__init__(config)
        self.param_type_embeddings = nn.Embedding(
            len(PARAM_TYPE_BY_LABEL), config.final_dim
        )
        self.positional_embeddings = nn.Embedding(
            config.num_stroke_params, config.final_dim
        )

        dims = (
            [config.final_dim]
            + [config.hidden_dim] * (config.num_layers - 1)
            + [config.final_dim]
        )

        self.raw_param_projection = nn.Linear(3, config.final_dim)
        self.layer_norm = nn.LayerNorm(config.final_dim)

        self.layers = nn.ModuleList()
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            self.layers.append(nn.Linear(in_dim, out_dim))

    @override
    def embedding_dim(self) -> int:
        return self.config.final_dim

    @override
    def num_tokens(self) -> int:
        return 1

    def forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        # stroke_params: (B, num_params, 4)

        stroke_param_types = stroke_params[:, :, 0].long() # (B, num_params)

        stroke_param_data = stroke_params[:, :, 1:] # (B, num_params, 3)

        stroke_param_type_embeddings = self.param_type_embeddings(
            stroke_param_types
        )  # (B, num_params, final_dim)
        stroke_param_data_embeddings = self.raw_param_projection(
            stroke_param_data
        )  # (B, num_params, final_dim)

        pos_idx = torch.arange(stroke_params.shape[1], device=stroke_params.device)
        pos_embeddings = self.positional_embeddings(pos_idx).unsqueeze(
            0
        )  # (1, num_params, final_dim)

        # mean pooling over real stroke parameters
        is_real = stroke_param_types != Null.TYPE_LABEL
        x = (stroke_param_type_embeddings + stroke_param_data_embeddings + pos_embeddings) * is_real.unsqueeze(-1)
        x = x.sum(dim=1) / is_real.sum(dim=1).unsqueeze(-1).float()  # (B, final_dim)

        x = self.layer_norm(x)

        for i, layer in enumerate(self.layers):
            x = F.gelu(layer(x)) if i < len(self.layers) - 1 else layer(x)

        return x.unsqueeze(1)
