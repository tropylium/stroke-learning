"""PoolingTransformer — the simplest ExampleLearner.

Architecture:
  [CLS] + flat sequence of all example tokens (image then stroke, per pair)
         with pair-index and token-type embeddings added.
  → num_layers × standard pre-norm Transformer block (self-attention only)
  → LayerNorm on CLS token output
  → Linear(hidden_size, cond_dim)   — the stroke program embedding

Sequence layout for E examples, I image tokens, S stroke tokens:
  position 0          : CLS token
  positions 1 … E·I  : image tokens (pair 0 first, then pair 1, …)
                        each token += pair_embed[e] + type_embed[IMAGE]
  positions E·I+1 … E·(I+S): stroke tokens (same ordering)
                        each token += pair_embed[e] + type_embed[STROKE]

All tokens are expected to have dimension == hidden_size; the caller is
responsible for ensuring the ImageEmbedder and StrokeEmbedder both produce
embeddings of this size.
"""

from typing import Literal

import torch
import torch.nn as nn
from pydantic import model_validator

from ..model import ExampleLearner, ExampleLearnerConfig, register_example_learner

_IMAGE_TYPE = 0
_STROKE_TYPE = 1


class PoolingTransformerConfig(ExampleLearnerConfig):
    type: Literal["pooling_transformer"] = "pooling_transformer"
    num_layers: int
    num_heads: int
    dropout: float = 0.0

    @model_validator(mode="after")
    def _validate(self):
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_heads ({self.num_heads})."
            )
        return self


class _TransformerBlock(nn.Module):
    """Pre-norm Transformer block (self-attention only, no adaLN)."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        mlp_hidden = hidden_size * 4
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


@register_example_learner("pooling_transformer")
class PoolingTransformer(ExampleLearner[PoolingTransformerConfig]):
    """Transformer that pools example (image, stroke) pairs into a program embedding.

    Args (via config):
        hidden_size:  Token dimension. Must equal both ImageEmbedder and
                      StrokeEmbedder embedding_dim.
        num_examples: Number of input example pairs. Determines the size of
                      the pair-index embedding; must match the dataset.
        cond_dim:     Output dimension — passed to StrokeRenderer as cond.
        num_layers:   Depth of the Transformer.
        num_heads:    Attention heads.
        dropout:      Dropout rate applied in attention and MLP.
    """

    def __init__(self, config: PoolingTransformerConfig) -> None:
        super().__init__(config)

        H = config.hidden_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, H))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Pair-index embedding: tells the model which example pair a token came from.
        self.pair_embed = nn.Embedding(config.num_examples, H)

        # Token-type embedding: distinguishes image tokens from stroke tokens.
        self.type_embed = nn.Embedding(2, H)   # 0 = image, 1 = stroke

        self.blocks = nn.ModuleList([
            _TransformerBlock(H, config.num_heads, config.dropout)
            for _ in range(config.num_layers)
        ])

        self.norm = nn.LayerNorm(H, elementwise_affine=True, eps=1e-6)
        self.proj = nn.Linear(H, config.cond_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.pair_embed.weight, std=0.02)
        nn.init.normal_(self.type_embed.weight, std=0.02)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        image_tokens: torch.Tensor,  # (B, num_examples, num_img_tokens, hidden_size)
        stroke_tokens: torch.Tensor,  # (B, num_examples, num_str_tokens, hidden_size)
        return_prefix_embeddings: bool = False,
    ) -> torch.Tensor:
        """Pool example pairs into a program embedding.

        ``return_prefix_embeddings=False``: returns ``(B, cond_dim)``.
        ``return_prefix_embeddings=True``: returns ``(B, E, cond_dim)``
        where index ``k-1`` is the embedding from the first ``k`` examples.
        Implemented as E separate forward passes over the transformer
        stack — exact parity with the default path at ``k = E``.
        """
        B, E, I, H = image_tokens.shape
        S = stroke_tokens.shape[2]
        dev = image_tokens.device
        cfg = self.config

        if E != cfg.num_examples:
            raise ValueError(
                f"PoolingTransformer expected {cfg.num_examples} example(s) "
                f"(from config.num_examples) but received {E}."
            )

        # Positional + type embeddings are applied BEFORE any prefix slice
        # so that prefix-k's first k tokens use pair_embed[0..k-1] — i.e.
        # the same positions they'd receive in a full-E pass.
        pair_idx = torch.arange(E, device=dev)
        pair_emb = self.pair_embed(pair_idx)             # (E, H)
        image_tokens = image_tokens + pair_emb[None, :, None, :]
        stroke_tokens = stroke_tokens + pair_emb[None, :, None, :]

        img_type_emb = self.type_embed(torch.tensor(_IMAGE_TYPE, device=dev))  # (H,)
        str_type_emb = self.type_embed(torch.tensor(_STROKE_TYPE, device=dev))  # (H,)
        image_tokens = image_tokens + img_type_emb
        stroke_tokens = stroke_tokens + str_type_emb

        if not return_prefix_embeddings:
            return self._pool_prefix(image_tokens, stroke_tokens, k=E)

        outs = [
            self._pool_prefix(image_tokens, stroke_tokens, k=k) for k in range(1, E + 1)
        ]
        return torch.stack(outs, dim=1)  # (B, E, cond_dim)

    def _pool_prefix(
        self,
        image_tokens: torch.Tensor,  # (B, E, I, H) — already with pair/type emb
        stroke_tokens: torch.Tensor,  # (B, E, S, H) — already with pair/type emb
        k: int,
    ) -> torch.Tensor:  # (B, cond_dim)
        """Pool the first ``k`` examples into a program embedding.

        At ``k == E`` this is identical to the original single-pass forward.
        """
        B, _, I, H = image_tokens.shape
        S = stroke_tokens.shape[2]

        x = torch.cat([image_tokens[:, :k], stroke_tokens[:, :k]], dim=2)
        x = x.reshape(B, k * (I + S), H)

        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, H)
        x = torch.cat([cls, x], dim=1)  # (B, 1 + k*(I+S), H)

        for block in self.blocks:
            x = block(x)

        cls_out = self.norm(x[:, 0])  # (B, H)
        return self.proj(cls_out)  # (B, cond_dim)
