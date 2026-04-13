from typing import Literal, override

import torch
from pydantic import model_validator

from ..augment import Augment, AugmentConfig, register_augment
from ..stroke_params import StrokeParameter


class PermuteConfig(AugmentConfig):
    """Configuration for the Permute augment.

    Args:
        permutation: A fixed permutation of indices 0..N-1.  Every integer in
            range(len(permutation)) must appear exactly once.  The inverse is
            derived automatically at construction time.
    """
    type: Literal["permute"] = "permute"
    permutation: list[int]

    @model_validator(mode="after")
    def _validate(self):
        n = len(self.permutation)
        if sorted(self.permutation) != list(range(n)):
            raise ValueError(
                f"permutation must contain each index in range({n}) exactly once, "
                f"got {self.permutation}."
            )
        return self


@register_augment("permute")
class Permute(Augment[PermuteConfig]):
    """Reorder stroke parameters according to a fixed permutation.

    forward(): applies the stored permutation to the param list.
    inverse(): applies the inverse permutation, restoring the original order.

    The permutation is fixed at construction time (stored in config) so it is
    consistent across every forward/inverse call and fully reproducible from
    config alone.  All inputs must have exactly len(config.permutation) entries.

    Construction:
        Permute(PermuteConfig(permutation=[2, 0, 1]))   — explicit permutation
        Permute.random(length=4, rng=rng)               — random permutation
    """

    def __init__(self, config: PermuteConfig):
        super().__init__(config)
        n = len(config.permutation)
        self._perm = config.permutation
        # Precompute inverse permutation: inv[perm[i]] = i
        self._inv_perm: list[int] = [0] * n
        for i, p in enumerate(self._perm):
            self._inv_perm[p] = i
        # Register as tensors for efficient vectorised ops
        self._perm_t = torch.tensor(self._perm, dtype=torch.long)
        self._inv_perm_t = torch.tensor(self._inv_perm, dtype=torch.long)

    @override
    def forward(self, stroke_params: list[StrokeParameter]) -> list[StrokeParameter]:
        if len(stroke_params) != len(self._perm):
            raise ValueError(
                f"Permute.forward(): input length {len(stroke_params)} does not "
                f"match permutation length {len(self._perm)}."
            )
        return [stroke_params[i] for i in self._perm]

    @override
    def inverse(self, stroke_params: list[StrokeParameter]) -> list[StrokeParameter]:
        if len(stroke_params) != len(self._inv_perm):
            raise ValueError(
                f"Permute.inverse(): input length {len(stroke_params)} does not "
                f"match permutation length {len(self._inv_perm)}."
            )
        return [stroke_params[i] for i in self._inv_perm]

    @override
    def tensor_forward(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """Vectorised forward: index-select along the token dimension.

        Args:
            stroke_params: (B, N, 4) where N == len(permutation)
        Returns:
            (B, N, 4)
        """
        self._check_tensor_length(stroke_params, "tensor_forward")
        perm = self._perm_t.to(stroke_params.device)
        return stroke_params[:, perm, :]

    @override
    def tensor_inverse(self, stroke_params: torch.Tensor) -> torch.Tensor:
        """Vectorised inverse: index-select with the inverse permutation.

        Args:
            stroke_params: (B, N, 4) where N == len(permutation)
        Returns:
            (B, N, 4)
        """
        self._check_tensor_length(stroke_params, "tensor_inverse")
        inv = self._inv_perm_t.to(stroke_params.device)
        return stroke_params[:, inv, :]

    @classmethod
    def random(cls, length: int, rng: torch.Generator) -> "Permute":
        """Construct a Permute with a randomly generated permutation.

        Args:
            length: Number of slots to permute (e.g. max_num_params).
            rng:    torch.Generator used to sample the permutation.  The caller
                    is responsible for seeding it to ensure reproducibility.
        Returns:
            A Permute instance whose permutation is drawn from rng.
        """
        perm = torch.randperm(length, generator=rng).tolist()
        return cls(PermuteConfig(permutation=perm))

    def _check_tensor_length(self, stroke_params: torch.Tensor, name: str) -> None:
        N = stroke_params.shape[1]
        if N != len(self._perm):
            raise ValueError(
                f"Permute.{name}(): input token dimension {N} does not match "
                f"permutation length {len(self._perm)}."
            )
