from typing import Literal

import torch
import torch.nn as nn
from pydantic import model_validator

from ..model import (StrokeRenderer, StrokeRendererConfig,
                     register_stroke_renderer)


class DiTRendererConfig(StrokeRendererConfig):
    """
    Configuration for the DiT-based stroke renderer.

    Produces (image_channels, image_size, image_size) output (typically
    4×32×32 VAE latents when output_space='latent').

    Architecture overview:
      - num_stroke_tokens learned vectors (projected from embedding_dim) serve
        as the stroke representation tokens.
      - num_patches = (image_size // patch_size)^2 learned image tokens carry
        spatial content, each augmented with a positional embedding selected by
        pos_embed_type ("learned" or "sincos").
      - A learned token-type embedding (image vs. stroke) is added to all tokens.
      - num_layers DiT blocks with adaLN-Zero conditioning on an optional
        cond_dim signal (stroke program; unused when cond_dim is None).
      - Image tokens are extracted, passed through the final layer, and
        unpatchified to the output spatial shape.

    Head-dim is hidden_size // num_heads; the standard 64 is preserved by the
    default (384 // 6 = 64).
    """
    type: Literal["dit_renderer"] = "dit_renderer"

    hidden_size: int = 384       # transformer width (DiT-S baseline)
    num_layers: int = 6          # number of DiT blocks (DiT-S uses 12; half is ample for simple strokes)
    num_heads: int = 6           # attention heads; head_dim = hidden_size // num_heads = 64
    patch_size: int = 4          # spatial patch size; (image_size // patch_size)^2 = num_patches
    num_stroke_tokens: int = 1   # tokens allocated for the stroke embedding (ablation default: 1)
    pos_embed_type: Literal["learned", "sincos"] = "learned"
    # "learned" — nn.Parameter initialised to zero; trains freely.
    # "sincos"  — fixed 2D sinusoidal encoding (no gradient); good prior for
    #             large / variable grids but may under-resolve small ones.
    dropout: float = 0.1  # dropout applied to attention weights and residual paths

    @model_validator(mode="after")
    def _validate(self):
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be divisible by "
                f"num_heads={self.num_heads}."
            )
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size={self.image_size} must be divisible by "
                f"patch_size={self.patch_size}."
            )
        if self.embedding_dim != self.hidden_size:
            raise ValueError(
                f"DiTRenderer expects embedding_dim == hidden_size "
                f"(per-token dimension), got embedding_dim={self.embedding_dim} "
                f"vs hidden_size={self.hidden_size}. "
                f"Set the stroke embedder's proj_dim to {self.hidden_size}."
            )
        return self

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


@register_stroke_renderer("dit_renderer")
class DiTRenderer(StrokeRenderer[DiTRendererConfig]):
    def __init__(self, config: DiTRendererConfig):
        super().__init__(config)
        self.config = config

        H = config.hidden_size
        grid_size = config.image_size // config.patch_size

        # ---- Positional embedding for image tokens -----------------------
        if config.pos_embed_type == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, config.num_patches, H))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            pe = _get_2d_sincos_pos_embed(H, grid_size)  # (num_patches, H)
            self.register_buffer("pos_embed", pe.unsqueeze(0))  # (1, num_patches, H)

        # ---- Learned image content tokens --------------------------------
        # One per patch; these are the "query" slots that the transformer fills
        # given the stroke tokens.  Sinusoidal PE is added on top in forward().
        self.image_tokens = nn.Parameter(torch.zeros(1, config.num_patches, H))
        nn.init.trunc_normal_(self.image_tokens, std=0.02)

        # ---- Token-type embedding: 0 = image patch, 1 = stroke ----------
        # Added to every token so each type has a distinct learned bias.
        self.token_type_embed = nn.Embedding(2, H)

        # ---- Optional external adaLN conditioning projection ------------
        # Used when an outer stroke-program embedding conditions the renderer
        # (i.e. the example-learning task).  None → zero conditioning vector.
        self.cond_proj = (
            nn.Linear(config.cond_dim, H) if config.cond_dim is not None else None
        )

        # ---- Transformer body -------------------------------------------
        self.blocks = nn.ModuleList(
            [
                DiTBlock(H, config.num_heads, config.dropout)
                for _ in range(config.num_layers)
            ]
        )

        # ---- Final layer ------------------------------------------------
        self.final_layer = FinalLayer(H, config.patch_size, config.image_channels)

        self._init_weights()

    def _init_weights(self) -> None:
        # Zero-init the last Linear of every adaLN_modulation so that blocks
        # start as identity (shift=0, scale=0, gate=0) with zero conditioning.
        # Also zero-init the output projection so early outputs start clean.
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(
        self,
        stroke_tokens: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            stroke_tokens: (B, num_stroke_tokens, hidden_size) — token sequence
                           from StrokeEmbedder; each token has dimension hidden_size.
            cond:          (B, cond_dim) or None — optional external conditioning
                           signal (e.g. stroke program embedding); when None the
                           adaLN conditioning vector is zero.
        Returns:
            (B, image_channels, image_size, image_size)
        """
        B, num_stroke_tokens, _ = stroke_tokens.shape
        cfg = self.config
        H = cfg.hidden_size
        dev = stroke_tokens.device

        if num_stroke_tokens != cfg.num_stroke_tokens:
            raise ValueError(
                f"DiTRenderer expected {cfg.num_stroke_tokens} stroke token(s) "
                f"(from config.num_stroke_tokens), but received {num_stroke_tokens}. "
                f"Set dit_renderer.num_stroke_tokens to match the stroke embedder's "
                f"num_tokens() value."
            )

        # ---- Add token-type embedding to stroke tokens (type 1) ----------
        stroke_type = torch.ones(num_stroke_tokens, dtype=torch.long, device=dev)
        stroke_tokens = stroke_tokens + self.token_type_embed(stroke_type)

        # ---- Image tokens: (B, num_patches, H) --------------------------
        img_tokens = self.image_tokens.expand(B, -1, -1) + self.pos_embed
        img_type = torch.zeros(cfg.num_patches, dtype=torch.long, device=dev)
        img_tokens = img_tokens + self.token_type_embed(img_type)

        # ---- Concatenate: stroke first, image after ----------------------
        # Stroke: x[:, :num_stroke_tokens]   Image: x[:, num_stroke_tokens:]
        x = torch.cat([stroke_tokens, img_tokens], dim=1)  # (B, T, H)

        # ---- adaLN conditioning vector -----------------------------------
        if self.cond_proj is not None and cond is not None:
            c = self.cond_proj(cond)                  # (B, H)
        else:
            c = torch.zeros(B, H, device=dev, dtype=stroke_tokens.dtype)

        # ---- Transformer blocks -----------------------------------------
        for block in self.blocks:
            x = block(x, c)

        # ---- Extract image tokens and decode ----------------------------
        x = x[:, num_stroke_tokens:]              # (B, num_patches, H)
        x = self.final_layer(x, c)                    # (B, num_patches, p²·C)
        return self._unpatchify(x)                    # (B, C, H, W)

    def _adapt_unconditioned_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Insert cond_proj weights so strict loading succeeds.

        The pretrained unconditioned DiT has no cond_proj module.  The new
        conditioned model adds cond_proj: Linear(cond_dim, hidden_size).

        cond_proj keeps its Kaiming-uniform init rather than being zeroed.
        Zeroing it alongside the zero-init adaLN_modulation weights creates a
        gradient deadlock (d(loss)/d(cond_proj) = 0 always), permanently
        preventing the conditioning pathway from activating.  AdaLN-Zero's
        identity-at-init property is still satisfied since adaLN_modulation
        output remains zero at init regardless of cond_proj.
        """
        assert self.cond_proj is not None, "cond_proj must exist when cond_dim is set"
        state_dict["cond_proj.weight"] = self.cond_proj.weight.data.clone()
        state_dict["cond_proj.bias"] = self.cond_proj.bias.data.clone()
        return state_dict

    def _unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, num_patches, patch_size² * C) → (B, C, image_size, image_size)."""
        B = x.shape[0]
        patch_size = self.config.patch_size
        C = self.config.image_channels
        num_patches = self.config.image_size // patch_size   # patches per side

        x = x.reshape(B, num_patches, num_patches, patch_size, patch_size, C)
        # (B, g_h, g_w, p_h, p_w, C) → (B, C, g_h, p_h, g_w, p_w)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(B, C, num_patches * patch_size, num_patches * patch_size)


# ---------------------------------------------------------------------------
# Positional embedding helpers
# ---------------------------------------------------------------------------

def _get_2d_sincos_pos_embed(hidden_size: int, grid_size: int) -> torch.Tensor:
    """Build fixed 2D sinusoidal positional embeddings (pure PyTorch, no numpy).

    Encodes each patch at grid position (h, w) by concatenating the 1D sincos
    embeddings of h and w, each occupying hidden_size // 2 dimensions.

    Frequencies follow the standard 1/10000^(k / (D/2)) schedule, where D is
    the per-axis dimension (hidden_size // 2) and k indexes the frequency band.
    Grid positions are raw integers 0 … grid_size-1; for very small grids the
    effective frequency range is narrow, which is why "learned" PE may work
    better for the 4×4 / 8×8 grids used here.

    Args:
        hidden_size: total embedding dimension (must be divisible by 2).
        grid_size:   number of patches along one spatial axis.

    Returns:
        (grid_size * grid_size, hidden_size) float32 tensor.
    """
    assert hidden_size % 2 == 0
    half = hidden_size // 2          # dimensions allocated to each axis
    freq_bands = half // 2           # sin + cos pairs per axis

    omega = 1.0 / (10000.0 ** (
        torch.arange(freq_bands, dtype=torch.float64) / freq_bands
    ))                               # (freq_bands,)

    pos = torch.arange(grid_size, dtype=torch.float64)  # (grid_size,)
    out = torch.outer(pos, omega)                        # (grid_size, freq_bands)
    emb_1d = torch.cat([torch.sin(out), torch.cos(out)], dim=-1)  # (grid_size, half)

    # Tile over both axes: h varies along dim 0, w along dim 1
    emb_h = emb_1d[:, None, :].expand(grid_size, grid_size, half)  # (H, W, half)
    emb_w = emb_1d[None, :, :].expand(grid_size, grid_size, half)  # (H, W, half)

    emb = torch.cat([emb_h, emb_w], dim=-1)             # (H, W, hidden_size)
    return emb.reshape(grid_size * grid_size, hidden_size).float()


# ---------------------------------------------------------------------------
# Core building blocks (adapted from https://github.com/facebookresearch/DiT)
# ---------------------------------------------------------------------------

_MLP_RATIO = 4.0


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply adaLN shift/scale modulation to a sequence of tokens."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """DiT block with adaLN-Zero conditioning.

    Takes a sequence of tokens x and a conditioning vector c.
    When c is all-zeros and the adaLN linear is zero-initialized, the block
    acts as an identity residual — making zero-conditioning equivalent to
    no conditioning.
    """
    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # dropout here applies to attention weights
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * _MLP_RATIO)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size),
        )
        # Residual dropout applied after attention and MLP before the gated add
        self.drop = nn.Dropout(dropout)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, hidden_size) — token sequence
            c: (B, hidden_size)    — conditioning vector
        Returns:
            (B, T, hidden_size)
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * self.drop(attn_out)
        x = x + gate_mlp.unsqueeze(1) * self.drop(
            self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        )
        return x


class FinalLayer(nn.Module):
    """adaLN-Zero final layer: normalise, modulate, then project each token to
    patch_size² × out_channels values for unpatchifying."""
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, hidden_size)
            c: (B, hidden_size)
        Returns:
            (B, T, patch_size² * out_channels)
        """
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)
