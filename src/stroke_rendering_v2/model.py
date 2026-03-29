from abc import ABC, abstractmethod
from typing import Generic, TypeVar, get_args

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel


class StrokeRendererConfig(BaseModel):
    type: str
    embedding_dim: int
    image_size: int
    image_channels: int
    # When None the renderer is unconditional. Set to the conditioning vector
    # size (e.g. the transformer's embedding_dim) to enable AdaLN conditioning.
    cond_dim: int | None = None


CFG = TypeVar("CFG", bound=StrokeRendererConfig)


class StrokeRenderer(nn.Module, ABC, Generic[CFG]):
    def __init__(self, config: CFG):
        super().__init__()
        self.config = config

    @abstractmethod
    def forward(
        self,
        embedding: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            embedding: (B, embedding_dim) — stroke embedding from StrokeEmbedder
            cond:      (B, cond_dim) or None — optional conditioning signal
        Returns:
            (B, image_channels, image_size, image_size) — rendered image in [0, 1]
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_RENDERER_REGISTRY: dict[
    str, tuple[type[StrokeRenderer], type[StrokeRendererConfig]]
] = {}


def register_stroke_renderer(name: str):
    """Class decorator that registers a StrokeRenderer subclass by name.

    Automatically extracts the config type from the Generic parameter:

        @register_stroke_renderer("cnn")
        class AdaLNCNN(StrokeRenderer[AdaLNCNNConfig]):
            ...
    """
    def decorator(cls: type[StrokeRenderer]) -> type[StrokeRenderer]:
        if name in _RENDERER_REGISTRY:
            raise ValueError(
                f"StrokeRenderer '{name}' is already registered by "
                f"{_RENDERER_REGISTRY[name][0].__name__}"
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
                f"{cls.__name__} must inherit from StrokeRenderer[YourConfigType] "
                f"so the config type can be inferred automatically."
            )
        _RENDERER_REGISTRY[name] = (cls, config_type)
        return cls
    return decorator


def get_stroke_renderer_class(
    name: str,
) -> tuple[type[StrokeRenderer], type[StrokeRendererConfig]]:
    if name not in _RENDERER_REGISTRY:
        raise KeyError(
            f"Unknown renderer '{name}'. Registered: {list(_RENDERER_REGISTRY)}"
        )
    return _RENDERER_REGISTRY[name]


def build_stroke_renderer(config: DictConfig) -> StrokeRenderer:
    """Instantiate a StrokeRenderer from a Hydra DictConfig."""
    renderer_cls, config_cls = get_stroke_renderer_class(config.type)
    validated_config = config_cls(**OmegaConf.to_container(config, resolve=True))
    return renderer_cls(validated_config)
