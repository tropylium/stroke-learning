"""LatentPatchEmbedder — patchify + linear projection for pre-computed VAE latents.

The inverse of DiTRenderer._unpatchify:
  (B, C, H, W) → patchify → (B, num_patches, patch_size² · C)
               → Linear   → (B, num_patches, embedding_dim)
               → + sincos positional embedding

Intended for use with 4-channel VAE latents (e.g. 4 × 32 × 32).
"""

from typing import Literal

import torch
import torch.nn as nn
from pydantic import model_validator

from ..image_embedder import ImageEmbedder, ImageEmbedderConfig, register_image_embedder


class LatentPatchEmbedderConfig(ImageEmbedderConfig):
    type: Literal["latent_patch"] = "latent_patch"
    patch_size: int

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
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by "
                f"patch_size ({self.patch_size})."
            )
        expected = (self.image_size // self.patch_size) ** 2
        if self.num_tokens != expected:
            raise ValueError(
                f"num_tokens ({self.num_tokens}) does not match "
                f"(image_size // patch_size)² = {expected}."
            )
        if self.embedding_dim % 2 != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) must be even for 2D sincos PE."
            )
        return self

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def patch_dim(self) -> int:
        """Flattened patch dimension: patch_size² · image_channels."""
        return self.patch_size * self.patch_size * self.image_channels


@register_image_embedder("latent_patch")
class LatentPatchEmbedder(ImageEmbedder[LatentPatchEmbedderConfig]):
    """Patchify a VAE latent and project each patch to embedding_dim.

    Adds fixed 2D sinusoidal positional embeddings so spatial structure is
    preserved when the tokens are passed to the ExampleLearner.

    Forward:
        latents: (B, image_channels, image_size, image_size)
        returns: (B, num_patches, embedding_dim)
    """

    def __init__(self, config: LatentPatchEmbedderConfig) -> None:
        super().__init__(config)
        self.proj = nn.Linear(config.patch_dim, config.embedding_dim)
        pe = _get_2d_sincos_pos_embed(config.embedding_dim, config.grid_size)
        self.register_buffer("pos_embed", pe.unsqueeze(0))  # (1, num_patches, embedding_dim)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        B, C, H, W = latents.shape
        P = self.config.patch_size
        G = H // P

        # Patchify: (B, C, H, W) → (B, G*G, C*P*P)
        x = latents.reshape(B, C, G, P, G, P)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()   # (B, G, G, C, P, P)
        x = x.reshape(B, G * G, C * P * P)

        x = self.proj(x)              # (B, num_patches, embedding_dim)
        x = x + self.pos_embed        # add sincos PE
        return x


# ---------------------------------------------------------------------------
# 2D sinusoidal positional embedding (pure PyTorch)
# ---------------------------------------------------------------------------

def _get_2d_sincos_pos_embed(hidden_size: int, grid_size: int) -> torch.Tensor:
    """Build fixed 2D sinusoidal positional embeddings.

    Each patch at grid position (h, w) is encoded by concatenating the 1D
    sincos embeddings of h and w, each occupying hidden_size // 2 dimensions.

    Args:
        hidden_size: total embedding dimension (must be even).
        grid_size:   number of patches along one spatial axis.

    Returns:
        (grid_size², hidden_size) float32 tensor.
    """
    assert hidden_size % 2 == 0
    half = hidden_size // 2
    freq_bands = half // 2

    omega = 1.0 / (10000.0 ** (
        torch.arange(freq_bands, dtype=torch.float64) / freq_bands
    ))

    pos = torch.arange(grid_size, dtype=torch.float64)
    out = torch.outer(pos, omega)                              # (grid_size, freq_bands)
    emb_1d = torch.cat([torch.sin(out), torch.cos(out)], dim=-1)  # (grid_size, half)

    emb_h = emb_1d[:, None, :].expand(grid_size, grid_size, half)
    emb_w = emb_1d[None, :, :].expand(grid_size, grid_size, half)

    emb = torch.cat([emb_h, emb_w], dim=-1)                   # (grid_size, grid_size, hidden_size)
    return emb.reshape(grid_size * grid_size, hidden_size).float()
