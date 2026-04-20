from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generic, TypeVar, get_args

import torch
import torch.nn as nn
import yaml
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel


class ImageEmbedderConfig(BaseModel):
    type: str
    image_size: int
    image_channels: int
    num_tokens: int
    embedding_dim: int


CFG = TypeVar("CFG", bound=ImageEmbedderConfig)


class ImageEmbedder(nn.Module, ABC, Generic[CFG]):
    def __init__(self, config: CFG):
        super().__init__()
        self.config = config

    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, image_channels, image_size, image_size)
        Returns:
            (B, num_tokens, embedding_dim)
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        """Save this model to a directory as config.yaml + weights.pt."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "config.yaml", "w") as f:
            yaml.dump(self.config.model_dump(), f)
        torch.save(self.state_dict(), directory / "weights.pt")

    @classmethod
    def load(
        cls,
        directory: Path,
        device: torch.device | None = None,
    ) -> "ImageEmbedder":
        """Load an ImageEmbedder from a directory written by save()."""
        directory = Path(directory)
        device = device or torch.device("cpu")
        with open(directory / "config.yaml") as f:
            config_dict = yaml.safe_load(f)
        model = build_image_embedder(config_dict)
        model.load_state_dict(
            torch.load(directory / "weights.pt", map_location=device, weights_only=True)
        )
        return model.to(device).eval()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_IMAGE_EMBEDDER_REGISTRY: dict[str, tuple[type[ImageEmbedder], type[ImageEmbedderConfig]]] = {}


def register_image_embedder(name: str):
    """Class decorator that registers an ImageEmbedder subclass by name.

    Automatically extracts the config type from the Generic parameter:

        @register_image_embedder("token_cnn")
        class TokenCNN(ImageEmbedder[TokenCNNConfig]):
            ...
    """
    def decorator(cls: type[ImageEmbedder]) -> type[ImageEmbedder]:
        if name in _IMAGE_EMBEDDER_REGISTRY:
            raise ValueError(
                f"ImageEmbedder '{name}' is already registered by "
                f"{_IMAGE_EMBEDDER_REGISTRY[name][0].__name__}"
            )
        config_type = next(
            (
                get_args(base)[0]
                for base in cls.__orig_bases__
                if get_args(base)
            ),
            None,
        )
        if config_type is None:
            raise TypeError(
                f"{cls.__name__} must inherit from ImageEmbedder[YourConfigType] "
                f"so the config type can be inferred automatically."
            )
        _IMAGE_EMBEDDER_REGISTRY[name] = (cls, config_type)
        return cls
    return decorator


def get_image_embedder_class(
    name: str,
) -> tuple[type[ImageEmbedder], type[ImageEmbedderConfig]]:
    if name not in _IMAGE_EMBEDDER_REGISTRY:
        raise KeyError(
            f"Unknown image embedder '{name}'. Registered: {list(_IMAGE_EMBEDDER_REGISTRY)}"
        )
    return _IMAGE_EMBEDDER_REGISTRY[name]


def build_image_embedder(config: DictConfig | dict) -> ImageEmbedder:
    """Instantiate an ImageEmbedder from a Hydra DictConfig or a plain dict."""
    if isinstance(config, DictConfig):
        config_dict = OmegaConf.to_container(config, resolve=True)
    else:
        config_dict = config
    embedder_cls, config_cls = get_image_embedder_class(config_dict["type"])
    return embedder_cls(config_cls(**config_dict))
