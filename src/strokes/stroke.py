from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import drawsvg
import torch

# Define a type variable bound to Stroke
TStrokeParams = TypeVar("TStrokeParams", bound="StrokeParams")


class StrokeParams(ABC):
    """
    Base class for all strokes. A stroke represents a single drawing primitive
    with specific parameters (position, size, color, etc.).
    """

    @classmethod
    @abstractmethod
    def param_dim(cls) -> int:
        """
        The dimension of the parameter space of the stroke (i.e. the number of parameters required to describe a stroke).
        """
        pass

    @abstractmethod
    def draw(
        self, d: drawsvg.Drawing, rng: torch.Generator | None = None
    ) -> drawsvg.Drawing:
        """
        Draw this stroke onto a drawsvg.Drawing object.

        Args:
            d: Drawing object to draw onto
            rng: Optional random number generator (unused in most cases)

        Returns:
            The modified Drawing object
        """
        pass

    @abstractmethod
    def to_tensor(self) -> torch.Tensor:
        """
        Convert the stroke parameters to a tensor.

        Returns:
            Tensor of shape (param_dim,) containing the stroke parameters
        """
        pass

    @classmethod
    @abstractmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "StrokeParams":
        """
        Create a stroke instance from a parameter tensor.

        Args:
            tensor: Tensor of shape (param_dim,) containing stroke parameters

        Returns:
            Stroke instance
        """
        pass


class StrokeGenerator(ABC, Generic[TStrokeParams]):
    """
    Base generator class for creating random stroke instances.

    This class is parameterized by the specific stroke type it generates,
    e.g., StrokeGenerator[CircleStroke] generates CircleStroke instances.
    """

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
