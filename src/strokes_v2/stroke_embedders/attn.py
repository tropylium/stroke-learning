from typing import Literal, override

import torch
import torch.nn as nn

from ..stroke_embedder import (
    StrokeEmbedder,
    StrokeEmbedderConfig,
    register_stroke_embedder,
)
from ..stroke_params import PARAM_TYPE_BY_LABEL, Null


class AttentionEmbedderConfig(StrokeEmbedderConfig):
    type: Literal["attn"] = "attn"
    num_stroke_params: int
    final_dim: int
    num_heads: int
    num_layers: int
    hidden_dim: int
    dropout: float


@register_stroke_embedder("attn")
class AttentionEmbedder(StrokeEmbedder[AttentionEmbedderConfig]):
    def __init__(self, config: AttentionEmbedderConfig):
        super().__init__(config)
        self.param_type_embeddings = nn.Embedding(
            len(PARAM_TYPE_BY_LABEL), config.final_dim
        )
        self.positional_embeddings = nn.Embedding(
            config.num_stroke_params, config.final_dim
        )
        self.raw_param_projection = nn.Linear(3, config.final_dim)

        # CLS token: prepended to the param sequence, its output is the stroke embedding
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.final_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.final_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim,
            dropout=config.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)

    @override
    def embedding_dim(self) -> int:
        return self.config.final_dim

    @override
    def num_tokens(self) -> int:
        return 1

    def forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        # stroke_params: (B, num_stroke_params, 4)
        B = stroke_params.shape[0]

        stroke_param_types = stroke_params[:, :, 0].long()  # (B, num_stroke_params)
        stroke_param_data = stroke_params[:, :, 1:]         # (B, num_stroke_params, 3)

        type_embeddings = self.param_type_embeddings(stroke_param_types)  # (B, num_stroke_params, E)
        data_embeddings = self.raw_param_projection(stroke_param_data)    # (B, num_stroke_params, E)

        pos_idx = torch.arange(stroke_params.shape[1], device=stroke_params.device)
        pos_embeddings = self.positional_embeddings(pos_idx).unsqueeze(0)  # (1, num_stroke_params, E)

        x = type_embeddings + data_embeddings + pos_embeddings  # (B, num_stroke_params, E)

        # prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, E)
        x = torch.cat([cls, x], dim=1)          # (B, 1 + num_stroke_params, E)

        # mask: True = ignore. Null param slots are masked; CLS token is always unmasked.
        null_mask = stroke_param_types == Null.TYPE_LABEL          # (B, num_stroke_params)
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
        key_padding_mask = torch.cat([cls_mask, null_mask], dim=1)  # (B, 1 + num_stroke_params)

        x = self.transformer(x, src_key_padding_mask=key_padding_mask)  # (B, 1 + num_stroke_params, E)

        return x[:, :1, :]  # (B, 1, E) — CLS token as single stroke token
