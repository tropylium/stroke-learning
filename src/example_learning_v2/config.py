from typing import Literal

from pydantic import BaseModel, model_validator


class TrainingConfig(BaseModel):
    model_config = {"extra": "ignore"}

    epochs: int
    batch_size: int
    warmup_epochs: int = 10
    scheduler: Literal["constant", "cosine"] = "cosine"
    weight_decay: float = 1e-4
    train_size: int
    test_size: int
    grad_clip: float = 1.0

    # Per-module learning rates — all default to the same value for easy tuning.
    lr_stroke_embedder: float = 1e-4
    lr_image_embedder: float = 1e-4
    lr_example_learner: float = 1e-4
    lr_renderer: float = 1e-4

    # Fraction of each underlying stroke dataset reserved for training.
    # The remaining (1 - fraction) is strictly reserved for test evaluation,
    # preventing the renderer from memorising test strokes during training.
    stroke_train_fraction: float = 0.9


class WandbConfig(BaseModel):
    model_config = {"extra": "ignore"}

    disabled: bool = False
    project: str
    entity: str | None = None
    name: str | None = None
    notes: str | None = None
    tags: list[str] = []
    log_interval: int = 1
    test_interval: int = 20
    vis_batch_size: int = 4   # number of (example, gt_query, pred_query) triples to show


class ExampleLearningV2Config(BaseModel):
    model_config = {"extra": "ignore"}

    name: str = ""

    # Shorthand: stroke names resolved to strokes/{name} in the default dataset
    # directory.  Equivalent to listing the full path in stroke_dataset_dirs.
    strokes: list[str] = []

    # Full paths to stroke dataset directories (each must contain config.yaml,
    # params.pt, images.npz, and latents.npz).  Combined with resolved strokes
    # entries; at least one of strokes / stroke_dataset_dirs must be non-empty.
    stroke_dataset_dirs: list[str] = []

    # Unseen stroke evaluation (optional).  Same shorthand/full-path conventions
    # as above.  When non-empty, a separate evaluation is run on these strokes
    # during training to measure out-of-distribution generalisation.
    unseen_strokes: list[str] = []
    unseen_stroke_dataset_dirs: list[str] = []

    # Number of support examples shown to the ExampleLearner per data point.
    # Propagated automatically to example_learner.num_examples.
    num_examples: int

    # Number of query strokes the renderer must predict per data point.
    # Higher values force the ExampleLearner to generalise beyond specific examples.
    num_query: int

    # Maximum number of stroke parameters across all loaded stroke types.
    # Propagated to: pad augment max_length, permute augment length,
    # and (from-scratch only) stroke_embedder.max_tokens.
    max_num_params: int

    # Global embedding dimension shared by all models.
    # Propagated to: image_embedder.embedding_dim, example_learner.hidden_size,
    # example_learner.cond_dim, and (from-scratch only) stroke_embedder.proj_dim
    # and stroke_renderer.hidden_size.
    embedding_dim: int = 384

    # Augmentation pipeline applied to stroke param tensors in the dataset.
    # Each entry is a plain augment config dict, e.g.:
    #   {type: pad}
    #   {type: permute}
    # max_length / length are set automatically from max_num_params — no need
    # to specify them manually.
    augments: list[dict] = []

    # Seed for the ExampleLearningV2Dataset RNG.
    dataset_seed: int = 42

    # HuggingFace VAE model ID — used to decode latent outputs for visualisation.
    vae_model_id: str = "stabilityai/sd-vae-ft-mse"

    # ── Pretrained stroke models (mutually exclusive with from-scratch below) ──
    # When non-empty, the stroke embedder and renderer are loaded from this
    # stroke_rendering_v2 checkpoint and the renderer is adapted for conditioning
    # via weight surgery.
    pretrained_stroke_rendering_run_dir: str = ""
    pretrained_checkpoint: str = "final"

    # ── From-scratch stroke models (used when pretrained_stroke_rendering_run_dir
    #    is empty) ──
    # Both must be provided together.  They follow the same config-dict conventions
    # as stroke_rendering_v2 (type + hyperparameters; injected fields such as
    # embedding_dim, image_size, and cond_dim are filled in automatically).
    stroke_embedder: dict | None = None
    stroke_renderer: dict | None = None

    # Configs for the freshly initialised models (always required).
    # Note: embedding_dim, num_examples, cond_dim, hidden_size are propagated
    # automatically from the global fields above; you do not need to repeat them.
    image_embedder: dict
    example_learner: dict

    training: TrainingConfig
    wandb: WandbConfig

    @model_validator(mode="after")
    def _validate(self):
        # Resolve shorthand stroke names → full dataset paths and merge.
        resolved = [f"strokes/{s}" for s in self.strokes]
        self.stroke_dataset_dirs = resolved + self.stroke_dataset_dirs
        self.strokes = []   # consumed — prevent double-resolution on reload
        if not self.stroke_dataset_dirs:
            raise ValueError(
                "At least one stroke must be specified via 'strokes' or 'stroke_dataset_dirs'."
            )

        # Resolve unseen shorthand (optional — empty means no unseen evaluation).
        unseen_resolved = [f"strokes/{s}" for s in self.unseen_strokes]
        self.unseen_stroke_dataset_dirs = unseen_resolved + self.unseen_stroke_dataset_dirs
        self.unseen_strokes = []   # consumed

        if self.num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {self.num_examples}")
        if self.num_query < 1:
            raise ValueError(f"num_query must be >= 1, got {self.num_query}")

        # ── Propagate global fields to sub-configs ──────────────────────────
        # image_embedder
        self.image_embedder["embedding_dim"] = self.embedding_dim

        # example_learner
        self.example_learner["num_examples"] = self.num_examples
        self.example_learner["hidden_size"]  = self.embedding_dim
        self.example_learner["cond_dim"]     = self.embedding_dim

        # augments: set lengths from max_num_params
        for aug in self.augments:
            if aug.get("type") == "pad":
                aug["max_length"] = self.max_num_params
            elif aug.get("type") == "permute":
                aug["length"] = self.max_num_params

        # from-scratch only: propagate into stroke_embedder / stroke_renderer
        using_pretrained = bool(self.pretrained_stroke_rendering_run_dir)
        using_scratch = self.stroke_embedder is not None or self.stroke_renderer is not None

        if using_pretrained and using_scratch:
            raise ValueError(
                "Cannot specify both 'pretrained_stroke_rendering_run_dir' and "
                "'stroke_embedder'/'stroke_renderer'.  Use one or the other."
            )
        if not using_pretrained:
            if self.stroke_embedder is None or self.stroke_renderer is None:
                raise ValueError(
                    "When 'pretrained_stroke_rendering_run_dir' is empty you must "
                    "provide both 'stroke_embedder' and 'stroke_renderer' configs "
                    "for from-scratch training."
                )
            self.stroke_embedder["proj_dim"]   = self.embedding_dim
            self.stroke_embedder["max_tokens"] = self.max_num_params
            self.stroke_renderer["hidden_size"] = self.embedding_dim

        return self

    @property
    def from_scratch(self) -> bool:
        """True when training stroke models from scratch (no pretrained renderer)."""
        return not bool(self.pretrained_stroke_rendering_run_dir)
