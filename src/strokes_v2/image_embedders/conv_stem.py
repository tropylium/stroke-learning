"""ConvStemEmbedder — small conv stack acting as the patchifier.

Drop-in replacement for LatentPatchEmbedder: same input/output shape and same
sincos positional embedding, but the linear projection on flattened patches is
replaced by log2(patch_size) stride-2 conv layers followed by a 1×1 projection.

Motivation: Xiao et al., "Early Convolutions Help Transformers See Better"
(NeurIPS 2021). The conv stem introduces locality and translation-equivariance
priors that linear patchify lacks, which is particularly useful in low-data
regimes where a pure ViT-style linear projection is under-biased.

Shape flow (patch_size=4, image_size=32, image_channels=4, stem_channels=C,
embedding_dim=D):
    (B, 4, 32, 32)
      → Conv2d(4→C, s=2)  → GELU    → (B, C, 16, 16)
      → Conv2d(C→C, s=2)  → GELU    → (B, C,  8,  8)
      → Conv2d(C→D, k=1)             → (B, D,  8,  8)
      → flatten + transpose          → (B, 64, D)
      → + sincos PE                  → (B, 64, D)
"""

import math
from typing import Literal

import torch
import torch.nn as nn
from pydantic import model_validator

from ..image_embedder import ImageEmbedder, ImageEmbedderConfig, register_image_embedder
from .latent_patch import _get_2d_sincos_pos_embed


class ConvStemEmbedderConfig(ImageEmbedderConfig):
    type: Literal["conv_stem"] = "conv_stem"

    # Total downsampling factor; must be a power of 2 (>= 2). The stem contains
    # log2(patch_size) stride-2 conv layers so the spatial grid reduces from
    # image_size to image_size / patch_size.
    patch_size: int

    # Hidden channel width used throughout the stride-2 conv stack. The final
    # 1×1 conv projects this to embedding_dim.
    stem_channels: int

    # Kernel size for the stride-2 convs (1x1 final proj is fixed).
    kernel_size: int = 3

    @model_validator(mode="before")
    @classmethod
    def _inject_num_tokens(cls, data):
        """Compute num_tokens from image_size and patch_size if not provided."""
        if isinstance(data, dict) and "num_tokens" not in data:
            image_size = data.get("image_size")
            patch_size = data.get("patch_size")
            if image_size is not None and patch_size is not None:
                data["num_tokens"] = (image_size // patch_size) ** 2
        return data

    @model_validator(mode="after")
    def _validate(self):
        errors: list[str] = []
        if self.patch_size < 2 or (self.patch_size & (self.patch_size - 1)) != 0:
            errors.append(
                f"patch_size must be a power of 2 >= 2, got {self.patch_size}."
            )
        if self.image_size % self.patch_size != 0:
            errors.append(
                f"image_size ({self.image_size}) must be divisible by "
                f"patch_size ({self.patch_size})."
            )
        expected = (self.image_size // self.patch_size) ** 2
        if self.num_tokens != expected:
            errors.append(
                f"num_tokens ({self.num_tokens}) does not match "
                f"(image_size // patch_size)² = {expected}."
            )
        if self.embedding_dim % 2 != 0:
            errors.append(
                f"embedding_dim ({self.embedding_dim}) must be even for 2D sincos PE."
            )
        if self.stem_channels < 1:
            errors.append(f"stem_channels must be >= 1, got {self.stem_channels}.")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            errors.append(
                f"kernel_size must be a positive odd integer, got {self.kernel_size}."
            )
        if errors:
            raise ValueError(" | ".join(errors))
        return self

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_stem_layers(self) -> int:
        return int(math.log2(self.patch_size))


@register_image_embedder("conv_stem")
class ConvStemEmbedder(ImageEmbedder[ConvStemEmbedderConfig]):
    """Conv-stem tokenizer with sincos positional embedding.

    Forward:
        latents: (B, image_channels, image_size, image_size)
        returns: (B, num_tokens, embedding_dim)
    """

    def __init__(self, config: ConvStemEmbedderConfig) -> None:
        super().__init__(config)

        layers: list[nn.Module] = []
        in_c = config.image_channels
        pad = config.kernel_size // 2
        for _ in range(config.num_stem_layers):
            layers.append(nn.Conv2d(
                in_c, config.stem_channels,
                kernel_size=config.kernel_size, padding=pad, stride=2,
            ))
            layers.append(nn.GELU())
            in_c = config.stem_channels
        self.stem = nn.Sequential(*layers)

        self.final_proj = nn.Conv2d(
            config.stem_channels, config.embedding_dim, kernel_size=1
        )

        pe = _get_2d_sincos_pos_embed(config.embedding_dim, config.grid_size)
        self.register_buffer("pos_embed", pe.unsqueeze(0))  # (1, num_patches, embedding_dim)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        x = self.stem(latents)                     # (B, stem_channels, grid, grid)
        x = self.final_proj(x)                     # (B, embedding_dim, grid, grid)
        x = x.flatten(2).transpose(1, 2)           # (B, num_patches, embedding_dim)
        x = x + self.pos_embed
        return x
