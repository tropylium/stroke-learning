import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, model_validator

from ..model import (StrokeRenderer, StrokeRendererConfig,
                     register_stroke_renderer)


class NaiveCNNConfig(StrokeRendererConfig):
    embedding_dim: int = 64
    image_size: int = 128
    image_channels: int = 4
    num_linear_layers: int = 1
    transition_hidden_dim: int = 4096
    num_conv_blocks: int = 4

    @model_validator(mode="after")
    def validate_model(self):
        """Validate relationships between fields."""

        if self.num_linear_layers <= 0:
            raise ValueError(
                f"num_linear_layers must be positive, got {self.num_linear_layers}"
            )
        if self.num_conv_blocks <= 0:
            raise ValueError(
                f"num_conv_blocks must be positive, got {self.num_conv_blocks}"
            )
        if (
            self.transition_hidden_dim <= 0
            or not math.log2(self.transition_hidden_dim).is_integer()
        ):
            raise ValueError(
                f"transition_hidden_dim must be positive and a power of 2, got {self.transition_hidden_dim}"
            )

        if self.image_size <= 0 or not math.log2(self.image_size).is_integer():
            raise ValueError(
                f"image_size must be positive and a power of 2, got {self.image_size}"
            )

        # Validate architectural consistency
        # After num_conv_blocks, spatial size increases by 2^num_conv_blocks
        # So initial spatial size = image_size / (2^num_conv_blocks)
        initial_spatial_size = self.image_size // (2**self.num_conv_blocks)
        if initial_spatial_size < 1:
            raise ValueError(
                f"num_conv_blocks ({self.num_conv_blocks}) is too large for image_size ({self.image_size}). "
                f"Initial spatial size would be {initial_spatial_size}"
            )

        # transition_hidden_dim = initial_channels * initial_spatial_size^2
        # So initial_channels must divide transition_hidden_dim evenly
        initial_channels = self.transition_hidden_dim // (initial_spatial_size**2)
        if self.transition_hidden_dim != initial_channels * (initial_spatial_size**2):
            raise ValueError(
                f"transition_hidden_dim ({self.transition_hidden_dim}) must equal "
                f"initial_channels * {initial_spatial_size}^2 for the reshape to work. "
                f"With {self.num_conv_blocks} conv blocks and image_size {self.image_size}, "
                f"initial_channels would be {self.transition_hidden_dim / (initial_spatial_size ** 2)}"
            )

        return self


class UpScale(nn.Module):
    def __init__(
        self, input_dim: int, output_dim: int, apply_norm: bool = True
    ) -> None:
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        # TODO: switch to layer norm? instance norm is more meant for convolutional/ spatial data
        self.norm = nn.InstanceNorm1d(output_dim) if apply_norm else nn.Identity()
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int):
        """
        A block with two conv layers and PixelShuffle upsampling.

        Args:
            in_channels: Input channels
            mid_channels: Intermediate channels after first conv
            out_channels: Output channels after PixelShuffle
        """
        super().__init__()
        # First conv: in -> mid, with norm and activation
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 3, 1, 1)
        self.norm = nn.InstanceNorm2d(mid_channels)

        # Second conv: mid -> out_channels*4 (for PixelShuffle)
        self.conv2 = nn.Conv2d(mid_channels, out_channels * 4, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm(x)
        x = F.silu(x)
        x = self.conv2(x)
        x = self.pixel_shuffle(x)
        return x


@register_stroke_renderer("naive_cnn")
class NaiveCNN(StrokeRenderer[NaiveCNNConfig]):

    def __init__(self, config: NaiveCNNConfig) -> None:
        super().__init__(config)
        self.config = config

        # Build linear layers dynamically using UpScale
        self.upscale_layers = nn.ModuleList()

        # When conditioned, the stroke embedding and the conditioning vector are
        # concatenated before the first linear layer.
        first_dim = config.embedding_dim + (config.cond_dim or 0)

        # Calculate dimensions for linear layers (exponentially growing from hidden_dim)
        expansion_dims = [config.transition_hidden_dim]
        for i in range(config.num_linear_layers - 1):
            expansion_dims.append(int(expansion_dims[-1] // 2))
        dims = [first_dim] + expansion_dims[::-1]

        # Create UpScale layers
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            self.upscale_layers.append(UpScale(in_dim, out_dim, apply_norm=i > 0))

        # Build conv blocks dynamically
        self.conv_blocks = nn.ModuleList()

        # Calculate initial spatial size and channels from target image_size
        # Each ConvBlock doubles spatial dimensions via PixelShuffle
        # So: initial_spatial_size * (2^num_conv_blocks) = image_size
        self.initial_spatial_size = config.image_size // (2**config.num_conv_blocks)
        self.initial_channels = config.transition_hidden_dim // (
            self.initial_spatial_size**2
        )

        # Calculate channel progression for each block
        # Pattern: initial_channels -> initial_channels//2 -> ... -> image_channels
        channel_progression = [self.initial_channels]
        for i in range(config.num_conv_blocks - 1):
            channel_progression.append(channel_progression[-1] // 2)
        channel_progression.append(config.image_channels)

        # Create conv blocks
        # mid_channels for each block (doubles the in_channels)
        for i in range(config.num_conv_blocks):
            in_ch = channel_progression[i]
            mid_ch = in_ch * 2
            out_ch = channel_progression[i + 1]

            self.conv_blocks.append(ConvBlock(in_ch, mid_ch, out_ch))

    def forward(self, embedding: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        # embedding: (B, 1, embedding_dim) — squeeze token dim for linear layers
        x = embedding.squeeze(1)

        if self.config.cond_dim is not None:
            if cond is None:
                cond = torch.zeros(x.shape[0], self.config.cond_dim,
                                   device=x.device, dtype=x.dtype)
            x = torch.cat([x, cond], dim=-1)

        for upscale in self.upscale_layers:
            x = upscale(x)

        # Reshape to feature map using precomputed dimensions
        x = x.view(
            -1,
            self.initial_channels,
            self.initial_spatial_size,
            self.initial_spatial_size,
        )

        # Apply conv blocks
        for block in self.conv_blocks:
            x = block(x)

        # Apply final activation
        return torch.sigmoid(x)

    def _adapt_unconditioned_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Zero-pad the first linear weight to accommodate the new cond_dim columns."""
        key = "upscale_layers.0.fc.weight"
        old_w = state_dict[key]                          # (out, embedding_dim)
        pad = torch.zeros(
            old_w.shape[0], self.config.cond_dim,
            dtype=old_w.dtype, device=old_w.device,
        )
        state_dict[key] = torch.cat([old_w, pad], dim=1)  # (out, embedding_dim + cond_dim)
        return state_dict
