from abc import ABC, abstractmethod
from typing import Generic, TypeVar, get_args

import torch
import torch.nn as nn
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


def build_image_embedder(config: DictConfig) -> ImageEmbedder:
    """Instantiate an ImageEmbedder from a Hydra DictConfig."""
    embedder_cls, config_cls = get_image_embedder_class(config.type)
    validated_config = config_cls(**OmegaConf.to_container(config, resolve=True))
    return embedder_cls(validated_config)
