from typing import Literal

from pydantic import BaseModel, Field, model_validator


def _normalise_ratio(ratio: list[float], n: int, field: str) -> list[float]:
    """Normalise a ratio list to sum to 1, or return [] for uniform sampling."""
    if not ratio:
        return []
    if len(ratio) != n:
        raise ValueError(f"{field} has {len(ratio)} entries but strokes has {n}.")
    if any(r < 0 for r in ratio):
        raise ValueError(f"{field} must contain only non-negative values.")
    total = sum(ratio)
    if total == 0:
        raise ValueError(f"{field} must not sum to zero.")
    return [r / total for r in ratio]


class ContrastiveTrainingConfig(BaseModel):
    model_config = {"extra": "ignore"}

    epochs: int
    batch_size: int
    warmup_epochs: int = 10
    scheduler: Literal["constant", "cosine"] = "cosine"
    weight_decay: float = 1e-4
    train_size: int
    test_size: int
    grad_clip: float = 1.0

    # torch.compile via Accelerate's TorchDynamoPlugin (inductor backend).
    compile: bool = False

    # DataLoader worker count.  The stroke datasets live on CPU (see setup.py)
    # so __getitem__ is pure-CPU work and benefits from parallel workers.
    # Workers are re-forked each epoch (persistent_workers=False) so the
    # main-process ``update_epoch`` call propagates via COW fork.
    num_workers: int = 2

    # Fraction of the (B * num_examples) rendering tasks to randomly sample
    # each step before feeding the renderer.  Reduces renderer compute (which
    # dominates at current model sizes) at the cost of gradient noise on the
    # renderer's weights.  Sampling is done over the flattened batch×examples
    # axis after view-A is chosen as conditioning, so each step still covers
    # a diverse mixture of stroke types.  Value in (0, 1]; 1.0 disables.
    # Only applies in train_epoch; evaluate always renders the full set so
    # reconstruction loss metrics stay stable.
    renderer_subsample: float = Field(default=1.0, gt=0.0, le=1.0)

    # When true, run a single torch.profiler-wrapped training epoch (with a
    # wait/warmup/active schedule) and exit.  Writes the chrome trace to
    # <run_dir>/profile/.  Intended for diagnostic runs only — combine with
    # a small training.train_size so the active window covers real work.
    profile: bool = False

    # Fraction of each underlying stroke dataset reserved for training.
    stroke_train_fraction: float = 0.9

    # Per-module learning rates.
    lr_stroke_embedder: float = 1e-4
    lr_image_embedder: float = 1e-4
    lr_example_learner: float = 1e-4
    lr_renderer: float = 1e-4


class ContrastiveWandbConfig(BaseModel):
    model_config = {"extra": "ignore"}

    disabled: bool = False
    project: str
    entity: str | None = None
    name: str | None = None
    notes: str | None = None
    tags: list[str] = []
    log_interval: int = 1
    test_interval: int = 20

    # Number of (original, reconstruction) example pairs shown per stroke type
    # in the reconstruction grid.  Clamped at runtime to the number of examples
    # actually available (``num_examples`` in view B), so setting this higher
    # than ``num_examples`` is harmless.
    vis_batch_size: int = Field(default=3, ge=1)


class ContrastiveConfig(BaseModel):
    model_config = {"extra": "ignore"}

    name: str = ""

    # Stroke names resolved to strokes/{name}.  This is the sole source of
    # truth for which strokes the run uses; ``stroke_dataset_dirs`` is a
    # derived read-only property (see below).
    strokes: list[str] = []

    # Optional sampling weights, one per entry in strokes (any positive values,
    # automatically normalised to sum to 1). Defaults to uniform if omitted.
    strokes_ratio: list[float] = []

    # Unseen stroke evaluation (optional).
    unseen_strokes: list[str] = []

    # Optional sampling weights for unseen strokes (same conventions).
    unseen_strokes_ratio: list[float] = []

    # Number of support examples per view.
    # Propagated to example_learner.num_examples automatically.
    num_examples: int

    # Maximum number of stroke parameters across all loaded stroke types.
    # Propagated to stroke_embedder.max_tokens automatically.
    max_num_params: int

    # Shared embedding dimension used across all three models.
    # Propagated to image_embedder.embedding_dim, example_learner.hidden_size,
    # example_learner.cond_dim, and stroke_embedder.proj_dim automatically.
    # Individual sub-configs can still override after propagation if needed.
    embedding_dim: int

    # Augmentation pipeline applied to stroke param tensors in order.
    augments: list[dict] = []

    # Seed for the dataset RNG.
    dataset_seed: int = 42

    # Seed for global RNG (torch / numpy / random / CUDA) applied once at the
    # start of main() via ``accelerate.utils.set_seed``.  Controls model
    # parameter initialisation, dropout masks, and any other draw from the
    # default RNG.  Held independent from ``dataset_seed`` so data ordering
    # and model init can be varied separately (e.g. to check reproducibility
    # vs. run-to-run variance from weight init).
    seed: int = 0

    # Parent directory under which the per-run directory is created:
    #   <run_dir_root>/YYYY-MM-DD/HH-MM-SS_<name>/
    # Override to a scratch location (e.g. /tmp/...) for preflight / smoke runs
    # so they don't pollute the canonical runs/ tree.
    run_dir_root: str = "runs/example_contrastive"

    # Contrastive loss variant.
    # "supcon"  — Supervised Contrastive Loss (Khosla et al., 2020). Uses
    #             stroke_idx labels so all same-type items in a batch are
    #             treated as positives, eliminating false negatives.
    # "nt_xent" — NT-Xent / SimCLR. Only the paired view is treated as a
    #             positive; useful when there are many stroke types and
    #             false negatives become rare.
    loss_type: Literal["supcon", "nt_xent"] = "supcon"

    # Temperature for the contrastive loss (both supcon and nt_xent).
    temperature: float = 0.07

    # Weights of the two loss terms:
    #   total = lambda_contrastive * contrastive + lambda_recon * recon
    # Set either to 0 to ablate that term.  Note that with lambda_contrastive=0
    # the encoder stack still receives gradient through the reconstruction
    # term (z_a conditions the renderer); with lambda_recon=0 the renderer is
    # still built and evaluated but receives no gradient, so its saved weights
    # will be random.
    lambda_contrastive: float = 1.0
    lambda_recon: float = 1.0

    # HuggingFace VAE model ID used to decode latent tensors for visualisation.
    vae_model_id: str = "stabilityai/sd-vae-ft-mse"

    # Sub-configs. All four are required — there is no pretrained path here.
    # Fields propagated from the global config (num_examples, max_num_params,
    # embedding_dim) do not need to be repeated in these dicts.
    stroke_embedder: dict
    image_embedder: dict
    example_learner: dict
    stroke_renderer: dict

    training: ContrastiveTrainingConfig
    wandb: ContrastiveWandbConfig

    # ------------------------------------------------------------------
    # Derived read-only properties.  These are intentionally NOT Pydantic
    # fields so they do not appear in serialised YAML; ``strokes`` and
    # ``strokes_ratio`` remain the single source of truth across save/load.
    # ------------------------------------------------------------------

    @property
    def stroke_dataset_dirs(self) -> list[str]:
        return [f"strokes/{s}" for s in self.strokes]

    @property
    def unseen_stroke_dataset_dirs(self) -> list[str]:
        return [f"strokes/{s}" for s in self.unseen_strokes]

    @property
    def stroke_weights(self) -> list[float]:
        return _normalise_ratio(
            self.strokes_ratio, len(self.strokes), "strokes_ratio"
        )

    @property
    def unseen_stroke_weights(self) -> list[float]:
        return _normalise_ratio(
            self.unseen_strokes_ratio,
            len(self.unseen_strokes),
            "unseen_strokes_ratio",
        )

    @model_validator(mode="after")
    def _validate(self):
        if not self.strokes:
            raise ValueError("At least one stroke must be specified via 'strokes'.")
        # Trigger ratio validation eagerly (raises on bad lengths / signs / zero-sum).
        _ = self.stroke_weights
        _ = self.unseen_stroke_weights

        if self.num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {self.num_examples}")

        if self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")

        # ── Propagate global values into sub-configs ──────────────────────
        # Global values take precedence; sub-configs can still set other fields.
        self.example_learner = {
            **self.example_learner,
            "num_examples": self.num_examples,
            "hidden_size":  self.embedding_dim,
            "cond_dim":     self.embedding_dim,
        }
        self.image_embedder = {
            **self.image_embedder,
            "embedding_dim": self.embedding_dim,
        }
        # proj_dim is param_token-specific; only propagate when present or when
        # the embedder type is param_token (it won't hurt other types to include it
        # since unknown fields are ignored during model construction).
        self.stroke_embedder = {
            **self.stroke_embedder,
            "max_tokens": self.max_num_params,
            "proj_dim":   self.embedding_dim,
        }
        # Renderer hidden_size must equal embedding_dim (transformer width).
        # Other renderer fields (embedding_dim, image_size, image_channels,
        # num_stroke_tokens, cond_dim) are injected at model-build time since
        # they depend on the stroke dataset and the stroke embedder.
        self.stroke_renderer = {
            **self.stroke_renderer,
            "hidden_size": self.embedding_dim,
        }

        if self.lambda_contrastive < 0:
            raise ValueError(
                f"lambda_contrastive must be >= 0, got {self.lambda_contrastive}"
            )
        if self.lambda_recon < 0:
            raise ValueError(f"lambda_recon must be >= 0, got {self.lambda_recon}")

        return self
