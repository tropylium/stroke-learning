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
    # Must match example_learner.num_examples.
    num_examples: int

    # Number of query strokes the renderer must predict per data point.
    # Higher values force the ExampleLearner to generalise beyond specific examples.
    num_query: int

    # Maximum number of stroke parameters across all loaded stroke types.
    # All param tensors in the dataset are transformed by the augment pipeline.
    max_num_params: int

    # Augmentation pipeline applied to stroke param tensors in the dataset.
    # Each entry is a plain augment config dict, e.g.:
    #   {type: pad, max_length: 4}
    #   {type: permute, length: 4}   ← random permutation fixed per item
    # Augments are applied in the listed order.
    augments: list[dict] = []

    # Seed for the ExampleLearningV2Dataset RNG.
    dataset_seed: int = 42

    # HuggingFace VAE model ID — used to decode latent outputs for visualisation.
    vae_model_id: str = "stabilityai/sd-vae-ft-mse"

    # Pretrained stroke_rendering_v2 run to load the stroke embedder and renderer from.
    pretrained_stroke_rendering_run_dir: str
    pretrained_checkpoint: str = "final"

    # Configs for the two freshly initialised models.
    image_embedder: dict
    example_learner: dict

    training: TrainingConfig
    wandb: WandbConfig

    @model_validator(mode="after")
    def _validate(self):
        # Resolve shorthand stroke names → full dataset paths and merge.
        resolved = [f"strokes/{s}" for s in self.strokes]
        self.stroke_dataset_dirs = resolved + self.stroke_dataset_dirs
        if not self.stroke_dataset_dirs:
            raise ValueError(
                "At least one stroke must be specified via 'strokes' or 'stroke_dataset_dirs'."
            )

        # Resolve unseen shorthand (optional — empty means no unseen evaluation).
        unseen_resolved = [f"strokes/{s}" for s in self.unseen_strokes]
        self.unseen_stroke_dataset_dirs = unseen_resolved + self.unseen_stroke_dataset_dirs

        if self.num_examples < 1:
            raise ValueError(f"num_examples must be >= 1, got {self.num_examples}")
        if self.num_query < 1:
            raise ValueError(f"num_query must be >= 1, got {self.num_query}")
        el_num = self.example_learner.get("num_examples")
        if el_num is not None and el_num != self.num_examples:
            raise ValueError(
                f"example_learner.num_examples ({el_num}) must match "
                f"top-level num_examples ({self.num_examples})."
            )
        return self
