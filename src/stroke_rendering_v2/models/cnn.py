import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import model_validator

from ..model import StrokeRenderer, StrokeRendererConfig, register_stroke_renderer


class AdaLNCNNConfig(StrokeRendererConfig):
    type: Literal["cnn"] = "cnn"
    num_linear_layers: int = 4
    transition_hidden_dim: int = 4096
    num_conv_blocks: int = 3
    num_groups: int = 4

    @model_validator(mode="after")
    def validate_geometry(self):
        if not math.log2(self.image_size).is_integer():
            raise ValueError(f"image_size must be a power of 2, got {self.image_size}")
        if not math.log2(self.transition_hidden_dim).is_integer():
            raise ValueError(
                f"transition_hidden_dim must be a power of 2, got {self.transition_hidden_dim}"
            )
        initial_spatial = self.image_size // (2 ** self.num_conv_blocks)
        if initial_spatial < 1:
            raise ValueError(
                f"num_conv_blocks ({self.num_conv_blocks}) is too large for "
                f"image_size ({self.image_size})"
            )
        initial_channels = self.transition_hidden_dim // (initial_spatial ** 2)
        if self.transition_hidden_dim != initial_channels * (initial_spatial ** 2):
            raise ValueError(
                f"transition_hidden_dim ({self.transition_hidden_dim}) must equal "
                f"initial_channels * initial_spatial^2. With {self.num_conv_blocks} "
                f"conv blocks and image_size {self.image_size}, initial_spatial={initial_spatial} "
                f"requires transition_hidden_dim to be a multiple of {initial_spatial ** 2}."
            )
        return self


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------

class LinearBlock(nn.Module):
    """Single linear layer with LayerNorm + SiLU."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.fc(x)))


class AdaLNConvBlock(nn.Module):
    """
    Conv + GroupNorm + optional AdaLN conditioning + SiLU + Conv + PixelShuffle.

    When cond_dim is given, an ada_proj Linear is created (zero-initialised so
    it has no effect at init), allowing the block to be pretrained without
    conditioning and later fine-tuned with it without disruption.
    """

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        num_groups: int,
        cond_dim: int | None = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 3, 1, 1)
        # Use as many groups as possible without exceeding mid_channels
        effective_groups = min(num_groups, mid_channels)
        self.norm = nn.GroupNorm(effective_groups, mid_channels)

        if cond_dim is not None:
            self.ada_proj = nn.Linear(cond_dim, 2 * mid_channels)
            nn.init.zeros_(self.ada_proj.weight)
            nn.init.zeros_(self.ada_proj.bias)

        self.conv2 = nn.Conv2d(mid_channels, out_channels * 4, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        x = self.conv1(x)
        x = self.norm(x)
        if cond is not None and hasattr(self, "ada_proj"):
            scale, shift = self.ada_proj(cond).chunk(2, dim=1)
            x = x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        x = F.silu(x)
        x = self.conv2(x)
        return self.pixel_shuffle(x)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@register_stroke_renderer("cnn")
class AdaLNCNN(StrokeRenderer[AdaLNCNNConfig]):
    """
    CNN-based stroke renderer with optional AdaLN conditioning.

    Architecture:
      embedding → MLP expansion → reshape to (C, H, W) → AdaLNConvBlock × N → sigmoid

    The MLP expands embedding_dim to transition_hidden_dim via num_linear_layers
    layers with exponentially growing widths. The feature map is then upsampled
    via PixelShuffle blocks to the target image size.

    When cond_dim is configured, each ConvBlock's GroupNorm is modulated by the
    conditioning vector via learned scale/shift (zero-initialised — no effect
    before fine-tuning). Passing cond=None always disables conditioning.
    """

    def __init__(self, config: AdaLNCNNConfig):
        super().__init__(config)

        # --- MLP expansion: embedding_dim → transition_hidden_dim ---
        expansion_dims = [config.transition_hidden_dim]
        for _ in range(config.num_linear_layers - 1):
            expansion_dims.append(expansion_dims[-1] // 2)
        dims = [config.embedding_dim] + expansion_dims[::-1]

        self.linear_blocks = nn.Sequential(
            *[LinearBlock(in_d, out_d) for in_d, out_d in zip(dims[:-1], dims[1:])]
        )

        # --- Spatial reshape parameters ---
        self.initial_spatial = config.image_size // (2 ** config.num_conv_blocks)
        self.initial_channels = config.transition_hidden_dim // (self.initial_spatial ** 2)

        # --- Channel progression: initial_channels halving to image_channels ---
        channel_progression = [self.initial_channels]
        for _ in range(config.num_conv_blocks - 1):
            channel_progression.append(channel_progression[-1] // 2)
        channel_progression.append(config.image_channels)

        self.conv_blocks = nn.ModuleList(
            AdaLNConvBlock(
                in_channels=channel_progression[i],
                mid_channels=channel_progression[i] * 2,
                out_channels=channel_progression[i + 1],
                num_groups=config.num_groups,
                cond_dim=config.cond_dim,
            )
            for i in range(config.num_conv_blocks)
        )

    def forward(
        self,
        embedding: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.linear_blocks(embedding)
        x = x.view(-1, self.initial_channels, self.initial_spatial, self.initial_spatial)
        for block in self.conv_blocks:
            x = block(x, cond)
        return torch.sigmoid(x)
