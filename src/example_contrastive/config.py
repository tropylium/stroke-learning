from typing import Literal

from pydantic import BaseModel, Field, model_validator


class StrokeEntry(BaseModel):
    """Per-stroke metadata in ``strokes`` / ``unseen_strokes``.

    Under the hood every stroke is backed by a ``StrokeDataset`` — a plain
    stroke like ``circle`` is a degenerate 1-variant pipeline.  ``name`` is the
    pipeline spec string (e.g. ``circle+fixed(radius)``), which also serves as
    the directory name under ``strokes/``.  YAML accepts either the dict form
    (``{name: circle+fixed(radius), weight: 2}``) or the string shorthand
    (``circle+fixed(radius)``).
    """

    model_config = {"extra": "forbid"}

    name: str
    weight: float = Field(default=1.0, ge=0.0)
    max_examples: int | None = Field(default=None, gt=0)
    recon_only: bool = False


def _derive_weights(weights: list[float], field: str) -> list[float]:
    """Normalise entry weights to sum to 1; return [] if all equal.

    Empty list signals "no weights" to downstream ContrastiveDataset (uniform
    sampling), avoiding an unnecessary WeightedRandomSampler.
    """
    if not weights:
        return []
    total = sum(weights)
    if total == 0:
        raise ValueError(f"{field} weights must not sum to zero.")
    if all(w == weights[0] for w in weights):
        return []
    return [w / total for w in weights]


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

    compile: bool = False

    # Batch size for evaluation.  Defaults to train batch_size when None.
    # Variable-prefix eval does E renderer passes per item, so a smaller
    # eval batch avoids the rank-0 GPU memory spike without changing training.
    eval_batch_size: int | None = Field(default=64, gt=0)

    # DataLoader worker count.  The stroke datasets live on CPU (see setup.py)
    # so __getitem__ is pure-CPU work and benefits from parallel workers.
    num_workers: int = 2

    # Fraction of the (B * num_examples) rendering tasks to randomly sample
    # each step before feeding the renderer.  Reduces renderer compute at the
    # cost of gradient noise on the renderer's weights.
    renderer_subsample: float = Field(default=1.0, gt=0.0, le=1.0)

    profile: bool = False

    # Save a checkpoint every this many epochs (in addition to the final).
    # If epochs < checkpoint_interval, only the final checkpoint is saved.
    checkpoint_interval: int = 500

    # Fraction of per-variant example slots reserved for training; the
    # remainder goes to the test split.  Both splits see all variants of
    # every training stroke dataset — cross-variant generalisation is
    # measured via the separate ``unseen_strokes`` loader instead.
    stroke_train_fraction: float = 0.9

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

    # Number of (original, reconstruction) example pairs shown per entry in
    # the reconstruction grid.  Clamped at runtime to the number of examples
    # actually available in view B.
    vis_batch_size: int = Field(default=3, ge=1)


class ContrastiveConfig(BaseModel):
    model_config = {"extra": "ignore"}

    name: str = ""

    # Stroke catalogue.  Each entry is a ``StrokeEntry``; string shorthand
    # ``- circle+fixed(radius)`` is accepted and normalised.  Every entry is
    # resolved to a ``StrokeDataset`` on disk (``strokes/<name>/``); a
    # plain stroke like ``- circle`` is a degenerate 1-variant pipeline.
    strokes: list[StrokeEntry] = []

    # Optional unseen evaluation set — same schema as ``strokes``.
    unseen_strokes: list[StrokeEntry] = []

    num_examples: int
    max_num_params: int
    embedding_dim: int

    # Augmentation pipeline applied to stroke param tensors in order.
    augments: list[dict] = []

    dataset_seed: int = 42
    seed: int = 0

    run_dir_root: str = "runs/example_contrastive"

    loss_type: Literal["supcon", "nt_xent"] = "supcon"
    temperature: float = 0.07

    # Controls how ``recon_only`` strokes interact with the contrastive loss.
    # Retained for forward-compat with a future per-variant ``recon_only``
    # toggle; currently every variant is contrastive so this is inert.
    recon_as_negatives: bool = False

    # Proposal 3: variable-length example prefixes.
    variable_prefix: bool = False

    lambda_contrastive: float = 1.0
    lambda_recon: float = 1.0

    vae_model_id: str = "stabilityai/sd-vae-ft-mse"

    stroke_embedder: dict
    image_embedder: dict
    example_learner: dict
    stroke_renderer: dict

    # Optional pretrained checkpoints — one per module, each independent.
    # When set, the corresponding model is loaded from that path (the dir
    # saved by ``ContrastiveRun.save_checkpoint`` or compatible upstream
    # task) and validated against the global config; otherwise the matching
    # ``<module>`` dict above is used to build from scratch.
    # ``stroke_renderer_checkpoint`` additionally accepts an unconditioned
    # (stroke_rendering_v2) checkpoint — ``from_unconditioned`` weight
    # surgery is applied automatically when ``cond_dim`` is absent.
    stroke_embedder_checkpoint: str | None = None
    image_embedder_checkpoint: str | None = None
    example_learner_checkpoint: str | None = None
    stroke_renderer_checkpoint: str | None = None

    training: ContrastiveTrainingConfig
    wandb: ContrastiveWandbConfig

    # ------------------------------------------------------------------
    # Derived read-only properties.
    # ------------------------------------------------------------------

    @property
    def stroke_dataset_dirs(self) -> list[str]:
        return [f"strokes/{s.name}" for s in self.strokes]

    @property
    def unseen_stroke_dataset_dirs(self) -> list[str]:
        return [f"strokes/{s.name}" for s in self.unseen_strokes]

    @property
    def stroke_weights(self) -> list[float]:
        return _derive_weights([s.weight for s in self.strokes], "strokes")

    @property
    def stroke_is_contrastive(self) -> list[bool]:
        return [not s.recon_only for s in self.strokes]

    @property
    def unseen_stroke_weights(self) -> list[float]:
        return _derive_weights(
            [s.weight for s in self.unseen_strokes], "unseen_strokes"
        )

    @model_validator(mode="before")
    @classmethod
    def _coerce_entries(cls, data):
        """Accept string shorthand for ``strokes`` / ``unseen_strokes``."""
        if not isinstance(data, dict):
            return data
        for key in ("strokes", "unseen_strokes"):
            raw = data.get(key) or []
            entries: list = []
            for item in raw:
                if isinstance(item, str):
                    entries.append({"name": item})
                else:
                    entries.append(item)
            data[key] = entries
        return data

    @model_validator(mode="after")
    def _validate(self):
        if not self.strokes:
            raise ValueError("At least one entry must be specified via 'strokes'.")
        _ = self.stroke_weights
        _ = self.unseen_stroke_weights

        if self.num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {self.num_examples}")

        if self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")

        # ── Propagate global values into sub-configs ──────────────────────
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
        self.stroke_embedder = {
            **self.stroke_embedder,
            "max_tokens": self.max_num_params,
            "proj_dim":   self.embedding_dim,
        }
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
