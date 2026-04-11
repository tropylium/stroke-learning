from typing import Literal

import torch
import torch.nn as nn
from pydantic import model_validator

from ..image_embedder import ImageEmbedder, ImageEmbedderConfig, register_image_embedder


class TokenCNNConfig(ImageEmbedderConfig):
    type: Literal["token_cnn"] = "token_cnn"
    cnn_channels: int
    num_stem_layers: int

    @model_validator(mode="after")
    def check_num_tokens(self):
        grid_size = int(self.num_tokens ** 0.5)
        assert grid_size * grid_size == self.num_tokens, (
            f"num_tokens must be a perfect square, got {self.num_tokens}"
        )
        assert self.num_stem_layers >= 1, "num_stem_layers must be >= 1"
        spatial_after_stem = self.image_size // (2 ** self.num_stem_layers)
        assert spatial_after_stem >= grid_size, (
            f"{self.num_stem_layers} stride-2 layers reduce {self.image_size}px to "
            f"{spatial_after_stem}px, which is smaller than the pooling target "
            f"{grid_size}px (num_tokens={self.num_tokens}). "
            f"Reduce num_stem_layers or num_tokens."
        )
        return self

    @property
    def grid_size(self) -> int:
        return int(self.num_tokens ** 0.5)


@register_image_embedder("token_cnn")
class TokenCNN(ImageEmbedder[TokenCNNConfig]):
    """
    CNN-based image tokenizer. Applies a stride-1 conv stem to extract
    local features, then uses adaptive average pooling to produce a fixed
    grid of tokens, each projected to embedding_dim.

    Output: (B, num_tokens, embedding_dim)
    """

    def __init__(self, config: TokenCNNConfig):
        super().__init__(config)

        stem_layers: list[nn.Module] = []
        in_channels = config.image_channels
        for _ in range(config.num_stem_layers):
            stem_layers.extend([
                nn.Conv2d(in_channels, config.cnn_channels, kernel_size=3, padding=1, stride=2),
                nn.GELU(),
            ])
            in_channels = config.cnn_channels
        self.stem = nn.Sequential(*stem_layers)

        self.pool = nn.AdaptiveAvgPool2d(config.grid_size)
        self.token_proj = nn.Linear(config.cnn_channels, config.embedding_dim)
        self.token_norm = nn.LayerNorm(config.embedding_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, C, H, W)
        x = self.stem(images)                       # (B, cnn_channels, H, W)
        x = self.pool(x)                            # (B, cnn_channels, grid_size, grid_size)
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, num_tokens, cnn_channels)
        return self.token_norm(self.token_proj(x))  # (B, num_tokens, embedding_dim)
