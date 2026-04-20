from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generic, TypeVar, get_args

import torch
import torch.nn as nn
import yaml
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
            embedding: (B, num_tokens, embedding_dim) — token sequence from StrokeEmbedder
            cond:      (B, cond_dim) or None — optional conditioning signal
        Returns:
            (B, image_channels, image_size, image_size) — rendered image
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Conditioning adaptation
    # ------------------------------------------------------------------

    @classmethod
    def from_unconditioned(
        cls,
        config: CFG,
        cond_dim: int,
        state_dict: dict[str, torch.Tensor],
    ) -> "StrokeRenderer":
        """Build a conditioned model from an unconditioned pretrained state dict.

        Derives the conditioned config by injecting cond_dim into the original
        unconditioned config, constructs the renderer, then surgically adapts
        the pretrained state dict via _adapt_unconditioned_state_dict() so it
        can be loaded with strict=True.  New conditioning weights are
        zero-initialised so the model behaves identically to the pretrained
        checkpoint at the start of fine-tuning.

        Args:
            config:     Original unconditioned renderer config (cond_dim=None).
            cond_dim:   Dimension of the conditioning vector to add.
            state_dict: State dict from the pretrained unconditioned checkpoint.

        Returns:
            The conditioned model with pretrained weights loaded.
        """
        cond_config = config.model_copy(update={"cond_dim": cond_dim})
        model = cls(cond_config)
        adapted = model._adapt_unconditioned_state_dict(dict(state_dict))
        model.load_state_dict(adapted, strict=True)
        return model

    def _adapt_unconditioned_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Surgically adapt a pretrained unconditioned state dict for this model.

        Subclasses must override this to handle any weight-shape changes or
        new keys introduced by adding conditioning.  The returned dict is
        loaded with strict=True, so all current model keys must be present.

        The default implementation raises NotImplementedError.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _adapt_unconditioned_state_dict. "
            "Override this method to support from_unconditioned()."
        )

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
    ) -> "StrokeRenderer":
        """Load a StrokeRenderer from a directory written by save()."""
        directory = Path(directory)
        device = device or torch.device("cpu")
        with open(directory / "config.yaml") as f:
            config_dict = yaml.safe_load(f)
        model = build_stroke_renderer(config_dict)
        model.load_state_dict(
            torch.load(directory / "weights.pt", map_location=device, weights_only=True)
        )
        return model.to(device).eval()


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


def build_stroke_renderer(config: dict) -> StrokeRenderer:
    """Instantiate a StrokeRenderer from a plain config dict."""
    renderer_cls, config_cls = get_stroke_renderer_class(config["type"])
    return renderer_cls(config_cls(**config))
