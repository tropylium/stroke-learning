from typing import Literal, override

import torch
from pydantic import model_validator

from ..augment import Augment, AugmentConfig, register_augment
from ..stroke_params import StrokeParameter


class PermuteConfig(AugmentConfig):
    """Configuration for the Permute augment.

    Exactly one of `permutation` or `length` must be provided:

    permutation: list[int]
        Explicit permutation of indices 0..N-1.  Every integer in
        range(len(permutation)) must appear exactly once.  The augment
        is fully reproducible from config alone.

    length: int
        Number of slots to permute.  The permutation is generated randomly
        at construction time using the torch.Generator passed to __init__.
        The realised permutation is NOT stored back in the config, so
        reproducing it requires the same RNG state.
    """
    type: Literal["permute"] = "permute"
    permutation: list[int] | None = None
    length: int | None = None

    @model_validator(mode="after")
    def _validate(self):
        has_perm = self.permutation is not None
        has_len  = self.length is not None
        if has_perm == has_len:
            raise ValueError(
                "PermuteConfig: exactly one of 'permutation' or 'length' must be set."
            )
        if has_perm:
            n = len(self.permutation)
            if sorted(self.permutation) != list(range(n)):
                raise ValueError(
                    f"permutation must contain each index in range({n}) exactly once, "
                    f"got {self.permutation}."
                )
        if has_len and self.length < 1:
            raise ValueError(f"length must be >= 1, got {self.length}.")
        return self


@register_augment("permute")
class Permute(Augment[PermuteConfig]):
    """Reorder stroke parameters according to a fixed permutation.

    forward(): applies the stored permutation to the param list.
    inverse(): applies the inverse permutation, restoring the original order.

    The permutation is fixed at construction time and consistent across every
    forward/inverse call.  All inputs must have exactly N entries where N is
    the permutation length.

    Construction:
        Permute(PermuteConfig(permutation=[2, 0, 1]))
            Explicit permutation — fully reproducible from config alone.

        Permute(PermuteConfig(length=4), rng=rng)
            Random permutation drawn from rng at construction time.
            The caller is responsible for seeding rng for reproducibility.
    """

    def __init__(self, config: PermuteConfig, rng: torch.Generator | None = None):
        super().__init__(config, rng)

        if config.permutation is not None:
            perm = config.permutation
        else:
            if rng is None:
                raise ValueError(
                    "Permute: rng must be provided when PermuteConfig.length is set."
                )
            perm = torch.randperm(config.length, generator=rng).tolist()

        n = len(perm)
        self._perm = perm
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
            stroke_params: (B, N, 4) where N == permutation length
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
            stroke_params: (B, N, 4) where N == permutation length
        Returns:
            (B, N, 4)
        """
        self._check_tensor_length(stroke_params, "tensor_inverse")
        inv = self._inv_perm_t.to(stroke_params.device)
        return stroke_params[:, inv, :]

    def _check_tensor_length(self, stroke_params: torch.Tensor, name: str) -> None:
        N = stroke_params.shape[1]
        if N != len(self._perm):
            raise ValueError(
                f"Permute.{name}(): input token dimension {N} does not match "
                f"permutation length {len(self._perm)}."
            )
