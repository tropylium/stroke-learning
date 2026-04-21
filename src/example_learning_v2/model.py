from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generic, TypeVar, get_args

import torch
import torch.nn as nn
import yaml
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
        image_tokens: torch.Tensor,  # (B, num_examples, num_img_tokens, hidden_size)
        stroke_tokens: torch.Tensor,  # (B, num_examples, num_str_tokens, hidden_size)
        return_prefix_embeddings: bool = False,
    ) -> torch.Tensor:
        """Aggregate example tokens into a stroke program embedding.

        When ``return_prefix_embeddings=True``, returns one embedding per
        prefix length ``k = 1..num_examples`` — output shape
        ``(B, num_examples, cond_dim)``, with ``out[:, -1]`` identical to
        the default output.  Used by the variable-prefix training path to
        compute per-prefix reconstruction losses.  Subclasses
        are free to raise ``NotImplementedError`` for the True branch if
        prefix semantics don't apply.

        Default (``False``) return: ``(B, cond_dim)``.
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
    ) -> "ExampleLearner":
        """Load an ExampleLearner from a directory written by save()."""
        directory = Path(directory)
        device = device or torch.device("cpu")
        with open(directory / "config.yaml") as f:
            config_dict = yaml.safe_load(f)
        model = build_example_learner(config_dict)
        model.load_state_dict(
            torch.load(directory / "weights.pt", map_location=device, weights_only=True)
        )
        return model.to(device).eval()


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
