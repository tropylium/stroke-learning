"""ParamTokenEmbedder — one token per stroke parameter.

Each non-Null parameter in the (pre-padded) sequence is independently encoded
as a hidden-size token:

    token_i = type_proj[type](fourier_encode(data)) + type_embed(type) + pos_embed(within_type_idx)

Null positions produce a single shared learned embedding:

    token_i = type_embed(Null.TYPE_LABEL)

Because each token carries its own type and within-type positional signals, the
transformer can attend selectively to individual parameters — unlike flat-vector
embedders which compress everything into one token.

The input is assumed to be pre-padded to max_tokens via Pad augmentation;
no overflow checking is performed.
"""
import math
from typing import Literal, override

import torch
import torch.nn as nn

from ..stroke_embedder import (StrokeEmbedder, StrokeEmbedderConfig,
                               register_stroke_embedder)
from ..stroke_params import PARAM_TYPE_BY_LABEL, Null
from .utils import TYPE_SPECS, fourier_encode


class ParamTokenEmbedderConfig(StrokeEmbedderConfig):
    """Configuration for ParamTokenEmbedder.

    Args:
        max_tokens: Expected sequence length after Pad augmentation. Determines
            num_tokens() and must match the Pad augment's max_length.
        num_freqs:  Number of Fourier frequency bands per scalar. Each scalar
            maps to 2 * num_freqs values (sin + cos at each band).
        proj_dim:   Per-token output dimension. Should equal the downstream
            transformer's hidden_size (e.g. DiTRenderer's hidden_size).
    """
    model_config = {"extra": "ignore"}  # tolerate injected num_stroke_params

    type: Literal["param_token"] = "param_token"
    max_tokens: int
    num_freqs: int = 4
    proj_dim: int


@register_stroke_embedder("param_token")
class ParamTokenEmbedder(StrokeEmbedder[ParamTokenEmbedderConfig]):
    """Multi-token stroke embedder: one hidden-size token per parameter slot.

    Encoding per non-Null token:
      1. Fourier-encode the parameter's data scalars (base freq depends on type:
         2π for Angle, π for all others).
      2. Project via a per-type linear layer to proj_dim.
      3. Add a shared learned type embedding (distinguishes Position/Color/…).
      4. Add a shared learned within-type positional embedding (distinguishes
         e.g. width vs height within the Length group).

    Null tokens receive only the type embedding for Null.TYPE_LABEL (a single
    learned "empty slot" vector), with no Fourier projection or pos_embed.

    The output is (B, max_tokens, proj_dim) — all slots always present, Null
    slots acting as learned padding that the transformer can learn to ignore.
    """

    def __init__(self, config: ParamTokenEmbedderConfig):
        super().__init__(config)
        F = config.num_freqs
        H = config.proj_dim

        # Per-type linear: projects Fourier features to proj_dim.
        # Null is excluded — it has no Fourier encoding.
        self.type_projs = nn.ModuleDict({
            str(type_label): nn.Linear(spec.data_dims * 2 * F, H)
            for type_label, spec in TYPE_SPECS.items()
        })

        # Type embedding covers all labels including Null (TYPE_LABEL = 0).
        self.type_embed = nn.Embedding(len(PARAM_TYPE_BY_LABEL), H)

        # Within-type positional embedding: at most max_tokens positions per type.
        self.pos_embed = nn.Embedding(config.max_tokens, H)

    @override
    def embedding_dim(self) -> int:
        return self.config.proj_dim

    @override
    def num_tokens(self) -> int:
        return self.config.max_tokens

    @override
    def forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """
        Args:
            stroke_params: (B, max_tokens, 4) — pre-padded stroke parameter tensor.
        Returns:
            (B, max_tokens, proj_dim)
        """
        B, T, _ = stroke_params.shape
        device = stroke_params.device
        dtype = stroke_params.dtype

        type_labels = stroke_params[:, :, 0].long()  # (B, T)
        data = stroke_params[:, :, 1:]               # (B, T, 3)

        # Initialise every slot as the Null token embedding.
        null_labels = torch.full((B, T), Null.TYPE_LABEL, dtype=torch.long, device=device)
        output = self.type_embed(null_labels)  # (B, T, H)

        # Every ``type_projs[i]`` is run unconditionally on every forward,
        # even when no stroke slot currently has that type.
        for type_label, spec in TYPE_SPECS.items():
            mask = type_labels == type_label  # (B, T)

            # Within-type slot index: 0-indexed rank among matching params.
            slot_idx = (mask.long().cumsum(dim=1) - 1).clamp(min=0)  # (B, T)

            # Fourier-encode the relevant data dimensions.
            valid_data = data[:, :, :spec.data_dims].to(dtype)        # (B, T, data_dims)
            encoded = fourier_encode(valid_data, self.config.num_freqs, spec.base_freq)
            # (B, T, data_dims * 2 * F)

            # Project + additive type and position signals.
            proj = self.type_projs[str(type_label)]
            token = (
                proj(encoded)
                + self.type_embed(type_labels)
                + self.pos_embed(slot_idx)
            )  # (B, T, H)

            # Write only to positions where this type matches.
            output = torch.where(mask.unsqueeze(-1), token, output)

        return output
