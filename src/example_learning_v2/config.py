from typing import Literal

from pydantic import BaseModel, model_validator


def _normalise_ratio(ratio: list[float], n: int, field: str) -> list[float]:
    """Normalise a ratio list to sum to 1, or return [] for uniform sampling."""
    if not ratio:
        return []
    if len(ratio) != n:
        raise ValueError(f"{field} has {len(ratio)} entries but expects {n}.")
    if any(r < 0 for r in ratio):
        raise ValueError(f"{field} must contain only non-negative values.")
    total = sum(ratio)
    if total == 0:
        raise ValueError(f"{field} must not sum to zero.")
    return [r / total for r in ratio]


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

    # torch.compile via Accelerate's TorchDynamoPlugin (inductor backend).
    # Speeds up training after a one-time warm-up compilation.
    compile: bool = False

    # Per-module learning rates — all default to the same value for easy tuning.
    lr_stroke_embedder: float = 1e-4
    lr_image_embedder: float = 1e-4
    lr_example_learner: float = 1e-4
    lr_renderer: float = 1e-4

    # Fraction of each underlying stroke dataset reserved for training.
    # The remaining (1 - fraction) is strictly reserved for test evaluation,
    # preventing the renderer from memorising test strokes during training.
    stroke_train_fraction: float = 0.9

    # Number of epochs to keep the example learner frozen at the start of
    # training.  Only meaningful when example_learner_checkpoint is set;
    # validated to be 0 when training from scratch.  After this many epochs
    # the learner is unfrozen and trained normally at lr_example_learner.
    example_learner_freeze_epochs: int = 0

    # Weight on the single-view SupCon auxiliary loss applied to the learner's
    # cond vector (stroke_idx = class label; positives share a stroke type
    # within the batch).  The total objective is
    #     loss = MSE(renderer(q, z), q_target) + lambda_contrastive * SupCon(z)
    # Default 1.0 matches example_contrastive's auxiliary-term scaling and,
    # empirically, is needed to avoid the posterior-collapse attractor where
    # the renderer learns to ignore the cond vector. Set to 0.0 to recover
    # the pure-recon v2 baseline (for ablations / scientific control).
    lambda_contrastive: float = 1.0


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

    # Optional sampling weights, one per entry in the final combined stroke list
    # (shorthand strokes first, then stroke_dataset_dirs).  Any positive values;
    # automatically normalised to sum to 1.  Defaults to uniform if omitted.
    strokes_ratio: list[float] = []

    # Full paths to stroke dataset directories (each must contain config.yaml,
    # params.pt, images.npz, and latents.npz).  Combined with resolved strokes
    # entries; at least one of strokes / stroke_dataset_dirs must be non-empty.
    stroke_dataset_dirs: list[str] = []

    # Resolved at validation time — do not set manually.
    stroke_weights: list[float] = []

    # Unseen stroke evaluation (optional).  Same shorthand/full-path conventions
    # as above.  When non-empty, a separate evaluation is run on these strokes
    # during training to measure out-of-distribution generalisation.
    unseen_strokes: list[str] = []
    unseen_strokes_ratio: list[float] = []
    unseen_stroke_dataset_dirs: list[str] = []
    unseen_stroke_weights: list[float] = []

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

    # Temperature for the single-view SupCon auxiliary loss on the learner's
    # cond vector.  Matches example_contrastive's default.
    temperature: float = 0.07

    # Parent directory under which the per-run directory is created:
    #   <run_dir_root>/YYYY-MM-DD/HH-MM-SS_<name>/
    # Override to a scratch location (e.g. /tmp/...) for preflight / smoke runs
    # so they don't pollute the canonical runs/ tree.
    run_dir_root: str = "runs/example_learning_v2"

    # HuggingFace VAE model ID — used to decode latent outputs for visualisation.
    vae_model_id: str = "stabilityai/sd-vae-ft-mse"

    # ── Model configs (from-scratch) ───────────────────────────────────────────
    # Plain config dicts used when the corresponding _checkpoint field is null.
    # Relevant fields (proj_dim, max_tokens, hidden_size, etc.) are propagated
    # automatically from the global fields above.
    # image_size and image_channels are injected at setup time from the dataset.
    stroke_embedder: dict
    stroke_renderer: dict
    image_embedder: dict
    example_learner: dict

    # ── Pretrained model checkpoints (optional) ────────────────────────────────
    # When set to a model directory path (containing config.yaml + weights.pt),
    # the model is loaded from that checkpoint instead of being built from the
    # config dict above.  The loaded model is validated against the global config.
    # stroke_renderer_checkpoint supports both conditioned (example_learning_v2)
    # and unconditioned (stroke_rendering_v2) checkpoints — weight surgery is
    # applied automatically when cond_dim is absent.
    stroke_embedder_checkpoint: str | None = None
    stroke_renderer_checkpoint: str | None = None
    image_embedder_checkpoint: str | None = None
    example_learner_checkpoint: str | None = None

    training: TrainingConfig
    wandb: WandbConfig

    @model_validator(mode="after")
    def _validate(self):
        # Resolve shorthand stroke names → full dataset paths and merge.
        resolved = [f"strokes/{s}" for s in self.strokes]
        self.stroke_dataset_dirs = resolved + self.stroke_dataset_dirs
        self.stroke_weights = _normalise_ratio(
            self.strokes_ratio, len(self.stroke_dataset_dirs), "strokes_ratio"
        )
        self.strokes = []        # consumed — prevent double-resolution on reload
        self.strokes_ratio = []  # consumed
        if not self.stroke_dataset_dirs:
            raise ValueError(
                "At least one stroke must be specified via 'strokes' or 'stroke_dataset_dirs'."
            )

        # Resolve unseen shorthand (optional — empty means no unseen evaluation).
        unseen_resolved = [f"strokes/{s}" for s in self.unseen_strokes]
        self.unseen_stroke_dataset_dirs = unseen_resolved + self.unseen_stroke_dataset_dirs
        self.unseen_stroke_weights = _normalise_ratio(
            self.unseen_strokes_ratio, len(self.unseen_stroke_dataset_dirs), "unseen_strokes_ratio"
        )
        self.unseen_strokes = []        # consumed
        self.unseen_strokes_ratio = []  # consumed

        if self.num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {self.num_examples}")
        if self.num_query < 1:
            raise ValueError(f"num_query must be >= 1, got {self.num_query}")
        if self.training.example_learner_freeze_epochs > 0 and self.example_learner_checkpoint is None:
            raise ValueError(
                "training.example_learner_freeze_epochs is only valid when "
                "example_learner_checkpoint is set (pretrained model). "
                "Set example_learner_freeze_epochs=0 for from-scratch training."
            )

        # ── Propagate global fields to sub-configs ──────────────────────────
        self.image_embedder["embedding_dim"] = self.embedding_dim

        self.example_learner["num_examples"] = self.num_examples
        self.example_learner["hidden_size"]  = self.embedding_dim
        self.example_learner["cond_dim"]     = self.embedding_dim

        # augments: set lengths from max_num_params
        for aug in self.augments:
            if aug.get("type") == "pad":
                aug["max_length"] = self.max_num_params
            elif aug.get("type") == "permute":
                aug["length"] = self.max_num_params

        self.stroke_embedder["proj_dim"]    = self.embedding_dim
        self.stroke_embedder["max_tokens"]  = self.max_num_params
        self.stroke_renderer["hidden_size"] = self.embedding_dim

        return self
