from typing import Literal

from pydantic import BaseModel, Field, model_validator


class StrokeEntry(BaseModel):
    """Per-stroke metadata in ``strokes`` / ``unseen_strokes``.

    YAML accepts either the dict form (``{name: foo, weight: 2}``) or the
    string shorthand (``foo``, equivalent to ``{name: foo}``).
    """

    model_config = {"extra": "forbid"}

    name: str
    weight: float = Field(default=1.0, ge=0.0)

    # When True, the stroke participates in rendering + reconstruction loss
    # but is excluded from the contrastive loss (both as anchor and as
    # candidate).  Used to inject "diversity" strokes that enrich renderer
    # training without shaping the encoder's cluster geometry.
    recon_only: bool = False


class VariantEntry(BaseModel):
    """Per-variant-dataset metadata in ``variants``.

    ``name`` is the pipeline spec string (e.g. ``circle+fixed(radius)``),
    which also serves as the directory name under ``variants/``.
    YAML accepts either the dict form (``{name: circle+fixed(radius), weight: 2}``)
    or the string shorthand (``circle+fixed(radius)``).
    """

    model_config = {"extra": "forbid"}

    name: str
    weight: float = Field(default=1.0, ge=0.0)


def _derive_weights(weights: list[float], field: str) -> list[float]:
    """Normalise per-stroke weights to sum to 1; return [] if all equal.

    An empty list signals "no weights" to downstream ContrastiveDataset
    (uniform sampling), avoiding an unnecessary WeightedRandomSampler.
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

    # Stroke catalogue.  Each entry is a StrokeEntry (see above); string
    # shorthand ``- foo`` is accepted and normalised to ``{name: foo}``.
    # ``stroke_dataset_dirs`` / ``stroke_weights`` are derived read-only
    # properties (see below).
    strokes: list[StrokeEntry] = []

    # Variant dataset catalogue. Each entry is a VariantEntry; string
    # shorthand ``- circle+fixed(radius)`` is accepted.
    variants: list[VariantEntry] = []

    # Optional unseen-stroke evaluation set — same schema as ``strokes``.
    unseen_strokes: list[StrokeEntry] = []

    # Legacy: parallel per-stroke sampling weights.  Preserved for backward
    # compat with older configs; folded into ``strokes[i].weight`` at load
    # time (see ``_fold_legacy_ratios`` below).  Prefer inline ``weight:`` on
    # each stroke entry in new configs.
    strokes_ratio: list[float] = []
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

    # Controls how ``recon_only`` strokes interact with the contrastive loss:
    #   False (default): fully excluded — neither anchor rows nor negative
    #                    candidates.  The recon-only embedding is shaped only
    #                    by the reconstruction gradient.
    #   True           : excluded as anchors only; still appear as negative
    #                    candidates for contrastive rows (extra hard
    #                    negatives).  Their embeddings receive contrastive
    #                    gradient indirectly via other rows' softmax.
    # Only the (r, r) pair is always excluded regardless of mode.
    recon_as_negatives: bool = False

    # Variable-length example prefixes
    variable_prefix: bool = False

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
    # Derived read-only properties.  ``strokes`` / ``unseen_strokes`` are
    # the single source of truth; these are intentionally not fields so
    # they do not round-trip through YAML.
    # ------------------------------------------------------------------

    @property
    def stroke_dataset_dirs(self) -> list[str]:
        return [f"strokes/{s.name}" for s in self.strokes]

    @property
    def variant_dataset_dirs(self) -> list[str]:
        return [f"variants/{v.name}" for v in self.variants]

    @property
    def unseen_stroke_dataset_dirs(self) -> list[str]:
        return [f"strokes/{s.name}" for s in self.unseen_strokes]

    @property
    def stroke_weights(self) -> list[float]:
        return _derive_weights([s.weight for s in self.strokes], "strokes")

    @property
    def variant_weights(self) -> list[float]:
        return _derive_weights([v.weight for v in self.variants], "variants")

    @property
    def unseen_stroke_weights(self) -> list[float]:
        return _derive_weights(
            [s.weight for s in self.unseen_strokes], "unseen_strokes"
        )

    @property
    def stroke_is_contrastive(self) -> list[bool]:
        """Per-stroke mask: True = included in the contrastive loss."""
        return [not s.recon_only for s in self.strokes]

    @property
    def all_dataset_weights(self) -> list[float]:
        """Combined weights for strokes + variants in order."""
        return _derive_weights(
            [s.weight for s in self.strokes] + [v.weight for v in self.variants],
            "strokes+variants",
        )

    @model_validator(mode="before")
    @classmethod
    def _fold_legacy_ratios(cls, data):
        """Accept shorthand string entries and fold legacy ``*_ratio`` lists.

        Runs before per-field validation so ``strokes`` can be a mixed list
        of strings / dicts coming from YAML, and so conflicts between an
        inline ``weight:`` and a parallel ratio are caught before the
        entries are coerced into ``StrokeEntry``.
        """
        if not isinstance(data, dict):
            return data
        for strokes_key, ratio_key in (
            ("strokes", "strokes_ratio"),
            ("unseen_strokes", "unseen_strokes_ratio"),
            ("variants", None),
        ):
            raw = data.get(strokes_key) or []
            entries: list[dict] = []
            for item in raw:
                if isinstance(item, str):
                    entries.append({"name": item})
                elif isinstance(item, dict):
                    entries.append(dict(item))
                else:
                    entries.append(item)
            if ratio_key is not None:
                ratio = data.get(ratio_key) or []
                if ratio:
                    if len(ratio) != len(entries):
                        raise ValueError(
                            f"{ratio_key} has {len(ratio)} entries but "
                            f"{strokes_key} has {len(entries)}."
                        )
                    for entry, w in zip(entries, ratio):
                        if not isinstance(entry, dict):
                            continue
                        if "weight" in entry:
                            raise ValueError(
                                f"Stroke {entry.get('name')!r} has both an inline "
                                f"weight={entry['weight']} and a {ratio_key} "
                                f"entry of {w}; remove one."
                            )
                        entry["weight"] = w
            data[strokes_key] = entries
        return data

    @model_validator(mode="after")
    def _validate(self):
        if not self.strokes and not self.variants:
            raise ValueError("At least one entry must be specified via 'strokes' or 'variants'.")
        # Eagerly trip the zero-sum / all-zero-weight checks at load time.
        _ = self.stroke_weights
        _ = self.unseen_stroke_weights
        # The contrastive loss needs at least two contrastive sources
        # (non-recon-only strokes + all variants) for meaningful within-batch
        # negatives — fail fast rather than silently produce a degenerate loss.
        n_contrastive = sum(self.stroke_is_contrastive) + len(self.variants)
        if self.lambda_contrastive > 0 and n_contrastive < 2:
            raise ValueError(
                "Contrastive loss requires at least 2 contrastive sources "
                "(non-recon-only strokes + variant datasets); got "
                f"{n_contrastive}.  Either set lambda_contrastive=0, add more "
                "sources, or un-mark strokes as recon_only."
            )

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
