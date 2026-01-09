from abc import ABC, abstractmethod

import torch


class Stroke(ABC):
    """
    Base class for all strokes. A stroke is, most abstractly, any function with input being [0,1]^n and output being pixels on a 2D canvas.
    """
    @abstractmethod
    def __init__(self):
        pass

    @property
    @abstractmethod
    def param_dim(self) -> int:
        """
        The dimension of the parameter space of the stroke (i.e. the number of parameters required to describe a stroke).
        """
        pass

    @abstractmethod
    def generate_params(
        self, batch_size: int, rng: torch.Generator = None
    ) -> torch.Tensor:
        """
        Generate random parameters according to a suitable distribution for this stroke, such that every variation of the stroke is reflected given a sufficient (but reasonably small) number of samples.
        The parameters should have shape (batch_size, param_dim).
        The generator is used to ensure reproducibility of the random number generation.
        """
        pass

    @abstractmethod
    def draw(
        self, params: torch.Tensor, canvas_size: int, debug: bool = False
    ) -> torch.Tensor:
        """
        Draw a batch of strokes and return the result. The `params` should have shape (batch_size, param_dim). The output should have shape (batch_size, channels, height, width). If `debug` is True, draw representative debug points on the canvas.

        If you heavily use torch operations in this function, it is recommended to annotate this function with torch.compile.
        """
        pass

    @abstractmethod
    def params_to_str(self, params: torch.Tensor) -> str:
        """
        Return a string representation of the parameters.
        The parameters should have shape (batch_size, param_dim).
        """
        pass
