from typing import Literal

from pydantic import BaseModel, model_validator


class TrainingConfig(BaseModel):
    model_config = {"extra": "ignore"}

    epochs: int
    batch_size: int
    learning_rate: float
    train_size: int
    test_size: int
    loss: str = "mse"
    scheduler: Literal["constant", "cosine"] = "constant"
    weight_decay: float = 1e-3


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
    vis_batch_size: int = 8


class StrokeRenderingV2Config(BaseModel):
    model_config = {"extra": "ignore"}

    name: str = ""
    stroke_name: str
    # Populated after loading the dataset; takes precedence over stroke_name
    # when resolving the dataset directory (e.g. when reloading a saved run config).
    stroke_dataset: dict | None = None
    stroke_embedder: dict
    stroke_renderer: dict
    training: TrainingConfig
    wandb: WandbConfig
    # "pixel": renderer predicts RGBA images directly (original regime).
    # "latent": renderer predicts VAE latents; requires a dataset with pre-encoded
    #           latents (created by create_stroke_dataset.py). The VAE is loaded
    #           for evaluation visualisation only — not used during training.
    output_space: Literal["pixel", "latent"] = "pixel"
    vae_model_id: str = "stabilityai/sd-vae-ft-mse"

    @model_validator(mode="after")
    def _validate_output_space(self):
        renderer_type = self.stroke_renderer.get("type", "")
        if self.output_space == "latent" and renderer_type == "naive_cnn":
            raise ValueError(
                "stroke_renderer='naive_cnn' is not compatible with output_space='latent'. "
                "Use stroke_renderer=latent_cnn instead."
            )
        if self.output_space == "pixel" and renderer_type == "latent_cnn":
            raise ValueError(
                "stroke_renderer='latent_cnn' is not compatible with output_space='pixel'. "
                "Use stroke_renderer=naive_cnn instead."
            )
        if self.output_space == "latent" and self.training.loss != "mse":
            raise ValueError(
                f"loss='{self.training.loss}' is not compatible with output_space='latent' — "
                "latent channels have no spatial/alpha semantics. Use loss='mse'."
            )
        return self
