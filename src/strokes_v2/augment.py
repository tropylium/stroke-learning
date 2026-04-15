from abc import ABC, abstractmethod
from typing import Generic, TypeVar, get_args

import torch
from pydantic import BaseModel

from .stroke_params import StrokeParameter, list_to_tensor, tensor_to_list


class AugmentConfig(BaseModel):
    type: str

CFG = TypeVar("CFG", bound=AugmentConfig)


class Augment(ABC, Generic[CFG]):
    def __init__(self, config: CFG, rng: torch.Generator | None = None):
        self.config = config

    @abstractmethod
    def forward(self, stroke_params: list[StrokeParameter]) -> list[StrokeParameter]:
        """
        Perform the forward transform on the stroke parameters.
        """
        raise NotImplementedError

    @abstractmethod
    def inverse(self, stroke_params: list[StrokeParameter]) -> list[StrokeParameter]:
        """
        Perform the inverse transform on the stroke parameters.
        """
        raise NotImplementedError

    def tensor_forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """
        Perform the forward transform on a batch of stroke parameters in its tensor representation.
        """
        params_list = tensor_to_list(stroke_params)

        return list_to_tensor([self.forward(params) for params in params_list])

    def tensor_inverse(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """
        Perform the inverse transform on a batch of stroke parameters in its tensor representation.
        """
        params_list = tensor_to_list(stroke_params)

        return list_to_tensor([self.inverse(params) for params in params_list])


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_AUGMENT_REGISTRY: dict[str, tuple[type[Augment], type[AugmentConfig]]] = {}


def register_augment(name: str):
    """Class decorator that registers a Augment subclass by name.

    Automatically extracts the config type from the Generic parameter:

        @register_augment("mlp")
        class MLPAugment(Augment[MLPAugmentConfig]):
            ...
    """
    def decorator(cls: type[Augment]) -> type[Augment]:
        if name in _AUGMENT_REGISTRY:
            raise ValueError(
                f"Augment '{name}' is already registered by "
                f"{_AUGMENT_REGISTRY[name][0].__name__}"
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
                f"{cls.__name__} must inherit from Augment[YourConfigType] "
                f"so the config type can be inferred automatically."
            )
        _AUGMENT_REGISTRY[name] = (cls, config_type)
        return cls
    return decorator


def get_augment_class(
    name: str,
) -> tuple[type[Augment], type[AugmentConfig]]:
    if name not in _AUGMENT_REGISTRY:
        raise KeyError(
            f"Unknown augment '{name}'. Registered: {list(_AUGMENT_REGISTRY)}"
        )
    return _AUGMENT_REGISTRY[name]


def build_augment(config: dict, rng: torch.Generator | None = None) -> Augment:
    """Instantiate an Augment from a plain config dict.

    Dispatches on config["type"], validates against the registered config class,
    and constructs the augment.  Pass rng for augments that generate randomness
    at construction time (e.g. Permute with length specified).
    """
    augment_cls, config_cls = get_augment_class(config["type"])
    return augment_cls(config_cls(**config), rng=rng)