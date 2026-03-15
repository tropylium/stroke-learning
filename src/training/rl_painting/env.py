"""Batched painting environment for RL stroke-based rendering.

State:   [canvas (3ch), target (3ch), timestep (1ch)]  shape (B, 7, H, W)
Action:  stroke parameters for `strokes_per_step` strokes,       shape (B, strokes_per_step * param_dim)
Reward:  per-example normalized L2 improvement,                  shape (B,)

The renderer injected at construction determines whether stroke application
is differentiable (NeuralRenderer, training) or not (ClassicalRenderer, inference).
"""

import torch
from pydantic import BaseModel

from src.training.rl_painting.renderer import composite


class PaintEnvConfig(BaseModel):
    batch_size: int
    max_steps: int
    strokes_per_step: int
    param_dim: int
    canvas_size: int


class PaintEnv:
    def __init__(
        self,
        config: PaintEnvConfig,
        renderer,
        target_images: torch.Tensor,
        device: torch.device,
    ) -> None:
        """
        Args:
            config: Environment hyperparameters.
            renderer: NeuralRenderer or ClassicalRenderer instance.
            target_images: (N, 3, H, W) float [0,1] on device — the image dataset.
            device: Torch device.
        """
        self.config = config
        self.renderer = renderer
        self.target_images = target_images.to(device)
        self.device = device

        # Episode state (initialised by reset())
        self.canvas: torch.Tensor | None = None
        self.target: torch.Tensor | None = None
        self.step_num: int = 0
        self.initial_dist: torch.Tensor | None = None
        self.last_dist: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, indices: torch.Tensor | None = None) -> torch.Tensor:
        """Start a new episode.

        Args:
            indices: Optional (B,) long tensor of target image indices.
                     Sampled uniformly at random if None.

        Returns:
            obs: (B, 7, H, W) float [0, 1]
        """
        if indices is None:
            indices = torch.randint(
                len(self.target_images), (self.config.batch_size,), device=self.device
            )
        self.target = self.target_images[indices]          # (B, 3, H, W)
        self.canvas = torch.zeros_like(self.target)        # (B, 3, H, W)
        self.step_num = 0
        self.initial_dist = self._compute_dist()
        self.last_dist = self.initial_dist.clone()
        return self._get_obs()

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Apply one set of strokes and return the transition.

        Args:
            action: (B, strokes_per_step * param_dim) float [0, 1]

        Returns:
            obs:    (B, 7, H, W)
            reward: (B,) normalised L2 improvement (positive = better)
            done:   scalar bool, True when episode has reached max_steps
        """
        assert self.canvas is not None, "Call reset() before step()"

        # Apply each stroke sequentially
        for i in range(self.config.strokes_per_step):
            stroke_params = action[:, i * self.config.param_dim : (i + 1) * self.config.param_dim]
            stroke_rgba = self.renderer(stroke_params)     # (B, 4, H, W)
            self.canvas = composite(self.canvas, stroke_rgba)

        self.step_num += 1
        curr_dist = self._compute_dist()
        reward = (self.last_dist - curr_dist) / (self.initial_dist + 1e-8)
        self.last_dist = curr_dist
        done = self.step_num >= self.config.max_steps
        return self._get_obs(), reward, done

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> torch.Tensor:
        """Build the 7-channel observation tensor.

        Returns:
            (B, 7, H, W): channels are [canvas(3), target(3), timestep(1)]
            Timestep channel is filled with step_num / max_steps.
        """
        t = torch.full(
            (self.config.batch_size, 1, self.config.canvas_size, self.config.canvas_size),
            fill_value=self.step_num / self.config.max_steps,
            device=self.device,
        )
        return torch.cat([self.canvas, self.target, t], dim=1)

    def _compute_dist(self) -> torch.Tensor:
        """Mean per-pixel L2 distance between canvas and target.

        Returns:
            (B,) float
        """
        return ((self.canvas - self.target) ** 2).mean(dim=(1, 2, 3))
