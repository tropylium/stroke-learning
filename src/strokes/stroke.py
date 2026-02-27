from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import drawsvg
import torch
from pydantic import BaseModel

# Define a type variable bound to Stroke
TStrokeConfig = TypeVar("TStrokeConfig", bound="StrokeConfig")
TStrokeParams = TypeVar("TStrokeParams", bound="StrokeParams")


class StrokeConfig(BaseModel):
    """
    Base class for all stroke configurations. A stroke configuration represents the parameters that are used to generate a stroke.
    """


class StrokeParams(ABC):
    """
    Base class for all strokes. A stroke represents a single drawing primitive
    with specific parameters (position, size, color, etc.).
    """


class Stroke(ABC, Generic[TStrokeConfig, TStrokeParams]):
    """
    Base generator class for creating random stroke instances.

    This class is parameterized by the specific stroke type it generates,
    e.g., Stroke[CircleConfig, CircleParams] generates CircleParams instances.

    Class attributes (to be overridden by concrete classes):
        ConfigClass: The configuration class type
        ParamsClass: The parameters class type
    """

    # Class attributes that concrete classes should override
    ConfigClass: type[TStrokeConfig]
    ParamsClass: type[TStrokeParams]

    def __init__(self, config: TStrokeConfig):
        self.config = config

    @classmethod
    def default(cls) -> "Stroke[TStrokeConfig, TStrokeParams]":
        """Create a stroke instance with default config."""
        return cls(cls.ConfigClass())

    @abstractmethod
    def param_dim(self) -> int:
        pass

    @abstractmethod
    def generate(
        self, N: int, rng: torch.Generator | None = None
    ) -> list[TStrokeParams]:
        """
        Generate N random stroke instances according to a suitable distribution.

        Args:
            N: Number of strokes to generate
            rng: Optional random number generator for reproducibility

        Returns:
            List of stroke instances of type TStroke
        """
        pass

    @abstractmethod
    def draw(
        self,
        drawing: drawsvg.Drawing,
        param: TStrokeParams,
        rng: torch.Generator | None = None,
    ) -> drawsvg.Drawing:
        """
        Draw a single stroke onto an existing drawing.

        Args:
            drawing: The drawing to draw the stroke onto
            param: The stroke parameters to draw
            rng: Optional random number generator

        Returns:
            The modified drawing
        """
        pass

    @abstractmethod
    def single_param_to_tensor(self, param: TStrokeParams) -> torch.Tensor:
        """
        Convert a single stroke parameter to a 1D tensor of shape (param_dim,).
        """
        pass

    def params_to_tensor(self, params: list[TStrokeParams]) -> torch.Tensor:
        """
        Convert a batch of stroke parameters to a 2D tensor.

        Args:
            params: List of stroke parameters

        Returns:
            Tensor of shape (N, param_dim) containing the stroke parameters
        """
        return torch.stack([self.single_param_to_tensor(param) for param in params])

    @abstractmethod
    def single_tensor_to_param(self, tensor: torch.Tensor) -> TStrokeParams:
        """
        Convert a single tensor to a stroke parameter.
        """
        pass

    def tensor_to_params(self, tensor: torch.Tensor) -> list[TStrokeParams]:
        """
        Convert a tensor to a list of stroke parameters.

        Args:
            tensor: Tensor of shape (N, param_dim) containing the stroke parameters
        """
        return [self.single_tensor_to_param(tensor[i]) for i in range(tensor.shape[0])]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Stroke):
            return False
        return self.config == other.config

    def canonical_representation(self, params: torch.Tensor) -> torch.Tensor:
        """
        Convert a tensor of stroke parameters to a canonical representation.
        This is useful for strokes that have multiple equally valid parameters that produce the same output, for example by symmetry.

        This operation should be differentiable through Pytorch to enable training based on comparing predicted and target parameters.
        """
        return params
