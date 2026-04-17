"""LatentCNN — a ResNet-style renderer that produces 4×32×32 VAE latents.

Architecture:
  Linear head  : embedding_dim → base_channels * 16  (two FC layers)
  Reshape       : → (base_channels, 4, 4)
  Stage A       : num_res_blocks × ResBlock(base_channels)   @ 4×4
  Upsample A→B  : base_channels → base_channels//2           @ 8×8
  Stage B       : num_res_blocks × ResBlock(base_channels//2) @ 8×8
  Upsample B→C  : base_channels//2 → base_channels//4        @ 16×16
  Stage C       : num_res_blocks × ResBlock(base_channels//4) @ 16×16
  Upsample C→out: base_channels//4 → 4                       @ 32×32
  Output head   : Conv1×1(4, 4)  — no activation (latent values are unbounded)

Each Upsample block is a Conv3×3 followed by PixelShuffle(2).
ResBlocks use pre-activation (GroupNorm → SiLU → Conv → GroupNorm → SiLU → Conv)
with an identity skip connection (channels are constant within a stage).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import model_validator

from ..model import StrokeRenderer, StrokeRendererConfig, register_stroke_renderer

# Fixed output shape — this renderer is not designed for other sizes.
_LATENT_CHANNELS = 4
_LATENT_SIZE = 32
_LATENT_SPATIAL_START = 4   # initial spatial size after reshape
_GN_NUM_GROUPS = 8           # GroupNorm groups; all channel counts must be divisible by this


class LatentCNNConfig(StrokeRendererConfig):
    base_channels: int = 64   # channel width of stage A; halves each stage
    num_res_blocks: int = 2   # ResBlocks per stage
    num_stroke_tokens: int = (
        1  # tokens allocated for the stroke embedding (ablation default: 1)
    )

    @model_validator(mode="after")
    def _validate(self):
        if self.image_size != _LATENT_SIZE:
            raise ValueError(
                f"LatentCNN is fixed to image_size={_LATENT_SIZE} (VAE latent spatial size). "
                f"Got image_size={self.image_size}. Ensure output_space='latent' is set."
            )
        if self.image_channels != _LATENT_CHANNELS:
            raise ValueError(
                f"LatentCNN is fixed to image_channels={_LATENT_CHANNELS}. "
                f"Got image_channels={self.image_channels}."
            )
        if self.base_channels % _GN_NUM_GROUPS != 0:
            raise ValueError(
                f"base_channels ({self.base_channels}) must be divisible by "
                f"num_groups={_GN_NUM_GROUPS} used in GroupNorm."
            )
        return self


class _ResBlock(nn.Module):
    """Pre-activation residual block with GroupNorm."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_GN_NUM_GROUPS, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.norm2 = nn.GroupNorm(_GN_NUM_GROUPS, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return x + residual


class _UpsampleBlock(nn.Module):
    """PixelShuffle ×2 upsample with optional channel change.

    A single Conv3×3 produces out_channels*4 feature maps, which PixelShuffle
    rearranges into out_channels at double the spatial resolution.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * 4, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pixel_shuffle(self.conv(x))


@register_stroke_renderer("latent_cnn")
class LatentCNN(StrokeRenderer[LatentCNNConfig]):
    """ResNet-style latent renderer fixed to 4×32×32 output.

    Intended for use with output_space='latent' only. The output has no final
    activation since VAE latent values are unbounded.
    """

    def __init__(self, config: LatentCNNConfig) -> None:
        super().__init__(config)

        C = config.base_channels
        # When conditioned, the stroke embedding and conditioning vector are
        # concatenated before the linear head.
        first_dim = config.num_stroke_tokens * config.embedding_dim + (
            config.cond_dim or 0
        )
        self.linear = nn.Sequential(
            nn.Linear(first_dim, C * _LATENT_SPATIAL_START ** 2),
            nn.SiLU(),
        )

        # Stage A: C channels at 4×4
        self.stage_a = nn.Sequential(*[_ResBlock(C) for _ in range(config.num_res_blocks)])
        self.up_a = _UpsampleBlock(C, C // 2)       # → C//2 at 8×8

        # Stage B: C//2 channels at 8×8
        self.stage_b = nn.Sequential(*[_ResBlock(C // 2) for _ in range(config.num_res_blocks)])
        self.up_b = _UpsampleBlock(C // 2, C // 4)  # → C//4 at 16×16

        # Stage C: C//4 channels at 16×16
        self.stage_c = nn.Sequential(*[_ResBlock(C // 4) for _ in range(config.num_res_blocks)])
        self.up_c = _UpsampleBlock(C // 4, _LATENT_CHANNELS)  # → 4 at 32×32

        # Output head: 1×1 conv, no activation
        self.head = nn.Conv2d(_LATENT_CHANNELS, _LATENT_CHANNELS, 1)

    def forward(self, embedding: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        # embedding: (B, 1, embedding_dim) — squeeze token dim for linear layers
        x = embedding.reshape(
            -1, self.config.embedding_dim * self.config.num_stroke_tokens
        )

        if self.config.cond_dim is not None:
            if cond is None:
                cond = torch.zeros(x.shape[0], self.config.cond_dim,
                                   device=x.device, dtype=x.dtype)
            x = torch.cat([x, cond], dim=-1)

        x = self.linear(x)
        x = x.view(-1, self.config.base_channels, _LATENT_SPATIAL_START, _LATENT_SPATIAL_START)

        x = self.stage_a(x)
        x = self.up_a(x)

        x = self.stage_b(x)
        x = self.up_b(x)

        x = self.stage_c(x)
        x = self.up_c(x)

        return self.head(x)

    def _adapt_unconditioned_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Zero-pad the linear head weight to accommodate the new cond_dim columns."""
        key = "linear.0.weight"
        old_w = state_dict[key]                          # (C*16, embedding_dim)
        pad = torch.zeros(
            old_w.shape[0], self.config.cond_dim,
            dtype=old_w.dtype, device=old_w.device,
        )
        state_dict[key] = torch.cat([old_w, pad], dim=1)  # (C*16, embedding_dim + cond_dim)
        return state_dict
