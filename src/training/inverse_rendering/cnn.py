import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, model_validator


class StrokeCNNConfig(BaseModel):
    stroke_param_dim: int
    image_size: int
    image_channels: int
    num_linear_layers: int = 4
    transition_hidden_dim: int = 4096
    num_conv_blocks: int = 3
    use_residual_connections: bool = True  # Enable/disable residual shortcuts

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


class DownScale(nn.Module):
    """Linear layer with normalization and activation for dimension reduction."""
    
    def __init__(
        self, input_dim: int, output_dim: int, apply_norm: bool = True, apply_activation: bool = True
    ) -> None:
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim) if apply_norm else nn.Identity()
        self.activation = nn.SiLU() if apply_activation else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class ConvDownBlock(nn.Module):
    """Convolutional block with strided downsampling and optional residual connection."""
    
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int, use_residual: bool = True):
        """
        A block with two conv layers and strided downsampling.

        Args:
            in_channels: Input channels
            mid_channels: Intermediate channels after first conv
            out_channels: Output channels after downsampling
            use_residual: If True, use residual/shortcut connection
        """
        super().__init__()
        self.use_residual = use_residual
        
        # Main path
        # First conv: in -> mid (same spatial size)
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=mid_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.norm1 = nn.InstanceNorm2d(mid_channels)
        
        # Second conv: mid -> out with stride=2 (halves spatial dimensions)
        self.conv2 = nn.Conv2d(
            in_channels=mid_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1
        )
        self.norm2 = nn.InstanceNorm2d(out_channels)
        
        # Projection shortcut: match output dimensions
        # 1×1 conv with stride=2 to match spatial size and channels
        if self.use_residual:
            self.shortcut = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=2,
                padding=0
            )

    def forward(self, x):
        # Main path
        out = self.conv1(x)
        out = self.norm1(out)
        out = F.silu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        
        # Residual connection (if enabled)
        if self.use_residual:
            identity = self.shortcut(x)
            out = out + identity
        
        out = F.silu(out)  # Activation after addition (or just after conv if no residual)
        
        return out


class StrokeCNN(nn.Module):

    def __init__(self, config: StrokeCNNConfig) -> None:
        super().__init__()
        self.config = config

        # Build conv blocks dynamically (inverse of rendering)
        self.conv_blocks = nn.ModuleList()

        # For inverse rendering: downsample from image_size to feature map
        # Each ConvDownBlock halves spatial dimensions via stride=2
        # Final spatial size after all blocks: image_size / (2^num_conv_blocks)
        self.final_spatial_size = config.image_size // (2**config.num_conv_blocks)
        self.final_channels = config.transition_hidden_dim // (
            self.final_spatial_size**2
        )

        # Calculate channel progression for each block (REVERSED from rendering)
        # Pattern: image_channels -> ... -> final_channels (increasing channels)
        # Example: 3 -> 8 -> 16 -> 32
        channel_progression = [config.image_channels]
        for i in range(config.num_conv_blocks - 1):
            channel_progression.append(channel_progression[-1] * 2)
        channel_progression.append(self.final_channels)

        # Create conv down blocks
        # mid_channels for each block (doubles the in_channels)
        for i in range(config.num_conv_blocks):
            in_ch = channel_progression[i]
            mid_ch = in_ch * 2
            out_ch = channel_progression[i + 1]

            self.conv_blocks.append(
                ConvDownBlock(
                    in_channels=in_ch,
                    mid_channels=mid_ch,
                    out_channels=out_ch,
                    use_residual=config.use_residual_connections
                )
            )
        
        # Build linear layers dynamically using DownScale (inverse of rendering)
        self.downscale_layers = nn.ModuleList()

        # Calculate dimensions for linear layers (exponentially contracting)
        # Start from transition_hidden_dim, contract down to stroke_param_dim
        contraction_dims = [config.transition_hidden_dim]
        for i in range(config.num_linear_layers - 1):
            contraction_dims.append(int(contraction_dims[-1] // 2))
        # Add final stroke param dimension
        contraction_dims.append(config.stroke_param_dim)
        
        # Create DownScale layers: transition_hidden_dim -> ... -> stroke_param_dim
        for i, (in_dim, out_dim) in enumerate(zip(contraction_dims[:-1], contraction_dims[1:])):
            # Apply norm and activation to all but last layer (last layer outputs raw logits for sigmoid)
            is_final_layer = i == len(contraction_dims) - 2
            apply_norm = not is_final_layer
            apply_activation = not is_final_layer
            self.downscale_layers.append(
                DownScale(
                    input_dim=in_dim,
                    output_dim=out_dim,
                    apply_norm=apply_norm,
                    apply_activation=apply_activation
                )
            )

    def forward(self, x):
        # Input: (batch, image_channels, image_size, image_size)
        # Example: (batch, 3, 128, 128)
        
        # Apply conv blocks (spatial downsampling with channel expansion)
        for block in self.conv_blocks:
            x = block(x)
        
        # After conv blocks: (batch, final_channels, final_spatial_size, final_spatial_size)
        # Example: (batch, 32, 16, 16)
        
        # Flatten to 1D feature vector
        x = x.view(x.size(0), -1)  # (batch, transition_hidden_dim)
        
        # Apply linear layers with DownScale (dimension contraction)
        for downscale in self.downscale_layers:
            x = downscale(x)
        
        # Output: (batch, stroke_param_dim)
        # Final layer outputs raw logits (no activation)
        # Apply sigmoid to map to [0, 1] range
        x = torch.sigmoid(x)
        
        return x
