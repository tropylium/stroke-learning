from abc import ABC, abstractmethod
from typing import Generic, Type, TypeVar, get_args

import torch
import torch.nn as nn
from pydantic import BaseModel


class StrokeEmbedderConfig(BaseModel):
    type: str


CFG = TypeVar("CFG", bound=StrokeEmbedderConfig)


class StrokeEmbedder(nn.Module, ABC, Generic[CFG]):
    def __init__(self, config: CFG):
        super().__init__()
        self.config = config

    @abstractmethod
    def embedding_dim(self) -> int:
        """
        Returns:
            (int) — the dimension of the embedding space
        """
        raise NotImplementedError

    @abstractmethod
    def num_tokens(self) -> int:
        """
        The number of tokens each stroke is converted into.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """
        Args:
            stroke_params: (B, num_stroke_params, 4) — batch of stroke parameter tensors
        Returns:
            (B, num_tokens, embedding_dim) — token sequence per stroke
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_EMBEDDER_REGISTRY: dict[str, tuple[type[StrokeEmbedder], type[StrokeEmbedderConfig]]] = {}


def register_stroke_embedder(name: str):
    """Class decorator that registers a StrokeEmbedder subclass by name.

    Automatically extracts the config type from the Generic parameter:

        @register("mlp")
        class MLPEmbedder(StrokeEmbedder[MLPEmbedderConfig]):
            ...
    """
    def decorator(cls: type[StrokeEmbedder]) -> type[StrokeEmbedder]:
        if name in _EMBEDDER_REGISTRY:
            raise ValueError(
                f"Embedder '{name}' is already registered by "
                f"{_EMBEDDER_REGISTRY[name][0].__name__}"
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
                f"{cls.__name__} must inherit from StrokeEmbedder[YourConfigType] "
                f"so the config type can be inferred automatically."
            )
        _EMBEDDER_REGISTRY[name] = (cls, config_type)
        return cls
    return decorator


def get_stroke_embedder_class(
    name: str,
) -> tuple[type[StrokeEmbedder], type[StrokeEmbedderConfig]]:
    if name not in _EMBEDDER_REGISTRY:
        raise KeyError(
            f"Unknown embedder '{name}'. Registered: {list(_EMBEDDER_REGISTRY)}"
        )
    return _EMBEDDER_REGISTRY[name]


def build_stroke_embedder(config: dict) -> StrokeEmbedder:
    """Instantiate a StrokeEmbedder from a plain config dict.

    Dispatches on config["type"], validates against the registered config class,
    and constructs the embedder.
    """
    embedder_cls, config_cls = get_stroke_embedder_class(config["type"])
    return embedder_cls(config_cls(**config))
