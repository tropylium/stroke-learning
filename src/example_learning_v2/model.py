from abc import ABC, abstractmethod
from typing import Generic, TypeVar, get_args

import torch
import torch.nn as nn
from pydantic import BaseModel


class ExampleLearnerConfig(BaseModel):
    """Base configuration for all ExampleLearner models."""
    model_config = {"arbitrary_types_allowed": True}
    type: str
    hidden_size: int
    num_examples: int   # must match the dataset's num_examples
    cond_dim: int       # dimension of the output stroke program embedding


CFG = TypeVar("CFG", bound=ExampleLearnerConfig)


class ExampleLearner(nn.Module, ABC, Generic[CFG]):
    """Aggregates example (image, stroke param) pairs into a stroke program embedding.

    Receives pre-embedded tokens from an ImageEmbedder and StrokeEmbedder,
    and outputs a single conditioning vector per batch item that captures the
    shared style / behaviour of the stroke across all examples.

    The output is intended to be passed as `cond` to a StrokeRenderer.
    """

    def __init__(self, config: CFG) -> None:
        super().__init__()
        self.config = config

    @abstractmethod
    def forward(
        self,
        image_tokens: torch.Tensor,   # (B, num_examples, num_img_tokens, hidden_size)
        stroke_tokens: torch.Tensor,  # (B, num_examples, num_str_tokens, hidden_size)
    ) -> torch.Tensor:                # (B, cond_dim)
        """Aggregate example tokens into a stroke program embedding.

        Args:
            image_tokens:  Pre-embedded image tokens, one set per example.
            stroke_tokens: Pre-embedded stroke param tokens, one set per example.

        Returns:
            (B, cond_dim) — stroke program embedding for each batch item.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_LEARNER_REGISTRY: dict[
    str, tuple[type[ExampleLearner], type[ExampleLearnerConfig]]
] = {}


def register_example_learner(name: str):
    """Class decorator that registers an ExampleLearner subclass by name.

    Automatically extracts the config type from the Generic parameter:

        @register_example_learner("pooling_transformer")
        class PoolingTransformer(ExampleLearner[PoolingTransformerConfig]):
            ...
    """
    def decorator(cls: type[ExampleLearner]) -> type[ExampleLearner]:
        if name in _LEARNER_REGISTRY:
            raise ValueError(
                f"ExampleLearner '{name}' is already registered by "
                f"{_LEARNER_REGISTRY[name][0].__name__}"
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
                f"{cls.__name__} must inherit from ExampleLearner[YourConfigType] "
                f"so the config type can be inferred automatically."
            )
        _LEARNER_REGISTRY[name] = (cls, config_type)
        return cls
    return decorator


def get_example_learner_class(
    name: str,
) -> tuple[type[ExampleLearner], type[ExampleLearnerConfig]]:
    if name not in _LEARNER_REGISTRY:
        raise KeyError(
            f"Unknown example learner '{name}'. Registered: {list(_LEARNER_REGISTRY)}"
        )
    return _LEARNER_REGISTRY[name]


def build_example_learner(config: dict) -> ExampleLearner:
    """Instantiate an ExampleLearner from a plain config dict."""
    learner_cls, config_cls = get_example_learner_class(config["type"])
    return learner_cls(config_cls(**config))
