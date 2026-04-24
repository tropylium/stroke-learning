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
      - A learned token-type embedding (image vs. stroke, plus cond when
        cond_mode='token') is added to all tokens.
      - num_layers transformer blocks whose conditioning pathway is selected
        by ``cond_mode`` (see below).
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

    cond_mode: Literal["adaln", "token"] = "adaln"
    """How the external ``cond`` vector is delivered to the network.

    - ``adaln`` (default, DiT-style): project cond to ``hidden_size`` and
      drive AdaLN-Zero modulation in every block and the final layer.
      Pointwise channel-wise modulation shared across all tokens; strong
      inductive bias for global / low-rank conditioning signals (class,
      timestep) and the setting used by the original DiT paper.
    - ``token``: project cond to ``num_cond_tokens`` token(s), prepend them
      to the input sequence, and switch the blocks + final layer to plain
      pre-norm transformer form (LayerNorm with elementwise_affine=True, no
      AdaLN modulation).  Conditioning reaches image tokens via self-attention
      at every layer, giving a richer gradient path to the conditioning
      encoder and permitting per-query-token interaction — at the cost of
      losing AdaLN-Zero's identity-at-init property.
    """

    num_cond_tokens: int = 1
    """Number of tokens produced from the cond vector when
    ``cond_mode=='token'``.  ``cond_proj`` projects ``cond_dim`` →
    ``num_cond_tokens * hidden_size`` which is reshaped into a
    (B, num_cond_tokens, hidden_size) token block.  Ignored when
    ``cond_mode=='adaln'``.
    """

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
        if self.cond_mode == "token":
            if self.cond_dim is None:
                raise ValueError(
                    "cond_mode='token' requires cond_dim to be set "
                    "(an unconditioned model has no cond vector to turn "
                    "into a token)."
                )
            if self.num_cond_tokens < 1:
                raise ValueError(
                    f"num_cond_tokens must be >= 1, got {self.num_cond_tokens}."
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
        use_adaln = config.cond_mode == "adaln"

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
        # Plus 2 = cond when cond_mode='token'.  Added to every token so each
        # type has a distinct learned bias.
        num_token_types = 3 if config.cond_mode == "token" else 2
        self.token_type_embed = nn.Embedding(num_token_types, H)

        # ---- Optional external conditioning projection ------------------
        # Used when an outer embedding (e.g. example-learner output) conditions
        # the renderer.  None → no conditioning pathway.
        #   adaln mode: project cond_dim → H — a single vector driving AdaLN.
        #   token mode: project cond_dim → num_cond_tokens * H, reshaped into
        #               (B, num_cond_tokens, H) tokens prepended to the sequence.
        if config.cond_dim is not None:
            cond_out_dim = (
                H * config.num_cond_tokens if config.cond_mode == "token" else H
            )
            self.cond_proj = nn.Linear(config.cond_dim, cond_out_dim)
        else:
            self.cond_proj = None

        # ---- Transformer body -------------------------------------------
        self.blocks = nn.ModuleList(
            [
                DiTBlock(H, config.num_heads, config.dropout, use_adaln=use_adaln)
                for _ in range(config.num_layers)
            ]
        )

        # ---- Final layer ------------------------------------------------
        self.final_layer = FinalLayer(
            H, config.patch_size, config.image_channels, use_adaln=use_adaln,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        # AdaLN mode: zero-init every adaLN_modulation's last Linear so that
        # blocks start as identity (shift=0, scale=0, gate=0) with zero c —
        # the canonical DiT "AdaLN-Zero" warmstart.  Token mode has no such
        # modulation; the blocks are plain pre-norm transformers from step 0.
        if self.config.cond_mode == "adaln":
            for block in self.blocks:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        # Always zero-init the final output projection so early outputs start
        # clean regardless of conditioning mode.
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
                           signal (e.g. stroke program embedding).
                           ``adaln`` mode: None falls back to a zero AdaLN vector.
                           ``token`` mode: None inserts zero cond token(s).
        Returns:
            (B, image_channels, image_size, image_size)
        """
        B, num_stroke_tokens, _ = stroke_tokens.shape
        cfg = self.config
        H = cfg.hidden_size
        dev = stroke_tokens.device
        dtype = stroke_tokens.dtype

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

        if cfg.cond_mode == "token":
            # ---- Cond token(s): type 2, prepended to the sequence --------
            k = cfg.num_cond_tokens
            if self.cond_proj is not None and cond is not None:
                cond_tokens = self.cond_proj(cond).view(B, k, H)
            else:
                cond_tokens = torch.zeros(B, k, H, device=dev, dtype=dtype)
            cond_type = torch.full((k,), 2, dtype=torch.long, device=dev)
            cond_tokens = cond_tokens + self.token_type_embed(cond_type)

            x = torch.cat([cond_tokens, stroke_tokens, img_tokens], dim=1)
            prefix = k + num_stroke_tokens
            for block in self.blocks:
                x = block(x)
            x = x[:, prefix:]                         # (B, num_patches, H)
            x = self.final_layer(x)                   # (B, num_patches, p²·C)
        else:
            # ---- AdaLN conditioning vector --------------------------------
            x = torch.cat([stroke_tokens, img_tokens], dim=1)
            if self.cond_proj is not None and cond is not None:
                c = self.cond_proj(cond)              # (B, H)
            else:
                c = torch.zeros(B, H, device=dev, dtype=dtype)
            for block in self.blocks:
                x = block(x, c)
            x = x[:, num_stroke_tokens:]              # (B, num_patches, H)
            x = self.final_layer(x, c)                # (B, num_patches, p²·C)

        return self._unpatchify(x)                    # (B, C, H, W)

    def _adapt_unconditioned_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Adapt a pretrained unconditioned DiT state dict for strict loading.

        The pretrained checkpoint was saved from an unconditioned adaln-mode
        model (no cond_proj).  Depending on the target ``cond_mode``, the new
        model differs from the pretrained along different axes:

        * ``adaln`` mode: only ``cond_proj`` is new.  It's filled from fresh
          Kaiming-uniform init rather than zeroed — zeroing alongside the
          zero-init ``adaLN_modulation`` weights would create a gradient
          deadlock (d(loss)/d(cond_proj) = 0 always), permanently preventing
          the conditioning pathway from activating.  AdaLN-Zero's
          identity-at-init property still holds because
          ``adaLN_modulation`` output is zero at init regardless of cond_proj.

        * ``token`` mode: the target has no ``adaLN_modulation`` modules
          (those keys are dropped from the pretrained SD), but gains
          elementwise-affine LayerNorm weights (``norm1/2``, ``norm_final``
          in every block and the final layer) which are filled from fresh
          init (weight=1, bias=0 by default).  ``token_type_embed`` grows
          from 2→3 rows; the first two rows come from the pretrained, the
          third (cond type) from fresh init.  There is no
          identity-at-init guarantee in token mode — the blocks are
          standard pre-norm transformers from step 0.
        """
        assert self.cond_proj is not None, "cond_proj must exist when cond_dim is set"
        fresh = self.state_dict()

        # Drop any pretrained keys that don't exist in the target model
        # (e.g. ``*.adaLN_modulation.*`` when loading into token mode).
        for k in list(state_dict.keys()):
            if k not in fresh:
                del state_dict[k]

        # Merge token_type_embed across differing shapes: keep the first N
        # pretrained rows (image, stroke) and fill any additional rows (cond)
        # from fresh init.
        key = "token_type_embed.weight"
        if key in state_dict and state_dict[key].shape != fresh[key].shape:
            merged = fresh[key].clone()
            n_pretrained = state_dict[key].shape[0]
            merged[:n_pretrained] = state_dict[key]
            state_dict[key] = merged

        # Fill any keys present in the target but missing from the pretrained
        # SD (cond_proj, elementwise_affine norm params in token mode, etc.)
        # from fresh initialisation.
        for k, v in fresh.items():
            if k not in state_dict:
                state_dict[k] = v.clone()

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
    """Transformer block with either AdaLN-Zero or plain pre-norm conditioning.

    ``use_adaln=True``  — DiT-style AdaLN-Zero: LayerNorm has no affine, and a
    conditioning vector c is projected to (shift, scale, gate) pairs that
    modulate attention and MLP residuals.  With zero c and zero-init modulation
    weights the block starts as an identity residual (stable warmstart).

    ``use_adaln=False`` — Plain pre-norm transformer: LayerNorm has learned
    affine, no ``adaLN_modulation``, no conditioning input.  Conditioning must
    reach the block through the token sequence (see DiTRenderer's
    ``cond_mode='token'`` pathway).  No identity-at-init property — the block
    is a standard pre-norm layer from step 0.
    """
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        use_adaln: bool = True,
    ):
        super().__init__()
        self.use_adaln = use_adaln
        # AdaLN provides the affine; plain pre-norm has its own.
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=not use_adaln, eps=1e-6)
        # dropout here applies to attention weights
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=not use_adaln, eps=1e-6)
        mlp_hidden = int(hidden_size * _MLP_RATIO)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size),
        )
        # Residual dropout applied after attention and MLP before the gated add
        self.drop = nn.Dropout(dropout)
        if use_adaln:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True),
            )

    def forward(
        self, x: torch.Tensor, c: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, hidden_size) — token sequence
            c: (B, hidden_size)    — conditioning vector (required iff use_adaln)
        Returns:
            (B, T, hidden_size)
        """
        if self.use_adaln:
            assert c is not None, "DiTBlock with use_adaln=True requires c."
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(c).chunk(6, dim=1)
            )
            x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
            attn_out, _ = self.attn(x_norm, x_norm, x_norm)
            x = x + gate_msa.unsqueeze(1) * self.drop(attn_out)
            x = x + gate_mlp.unsqueeze(1) * self.drop(
                self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
            )
        else:
            x_norm = self.norm1(x)
            attn_out, _ = self.attn(x_norm, x_norm, x_norm)
            x = x + self.drop(attn_out)
            x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class FinalLayer(nn.Module):
    """Final projection head: normalise, optionally modulate, then project each
    token to patch_size² × out_channels values for unpatchifying.

    ``use_adaln`` mirrors ``DiTBlock.use_adaln``.
    """
    def __init__(
        self,
        hidden_size: int,
        patch_size: int,
        out_channels: int,
        use_adaln: bool = True,
    ):
        super().__init__()
        self.use_adaln = use_adaln
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=not use_adaln, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        if use_adaln:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 2 * hidden_size, bias=True),
            )

    def forward(
        self, x: torch.Tensor, c: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, hidden_size)
            c: (B, hidden_size) — required iff use_adaln
        Returns:
            (B, T, patch_size² * out_channels)
        """
        if self.use_adaln:
            assert c is not None, "FinalLayer with use_adaln=True requires c."
            shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
            x = modulate(self.norm_final(x), shift, scale)
        else:
            x = self.norm_final(x)
        return self.linear(x)
