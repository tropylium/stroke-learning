"""DDPG agent for the RL painting task.

Model-based variant: the critic receives the predicted next canvas
(canvas_next = renderer(action) composited onto canvas) alongside the current
state, giving it direct visual access to the consequence of each action.

Coordinate channels are precomputed once and appended to all network inputs,
providing spatial awareness without any runtime overhead.
"""

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel

from src.training.rl_painting.actor import Actor, ActorConfig
from src.training.rl_painting.critic import Critic, CriticConfig
from src.training.rl_painting.env import PaintEnvConfig
from src.training.rl_painting.replay_buffer import ReplayBuffer
from src.training.rl_painting.renderer import apply_strokes


class DDPGConfig(BaseModel):
    # Network architecture
    actor_depth: Literal[18, 34, 50, 101, 152] = 18
    critic_depth: Literal[18, 34, 50, 101, 152] = 18

    # DDPG hyperparameters
    tau: float = 0.001          # Polyak soft-update rate
    discount: float = 0.95 ** 5  # ≈ 0.774; short effective horizon
    batch_size: int = 64
    buffer_capacity: int = 10000

    # Optimizers
    actor_lr: float = 1e-3
    critic_lr: float = 3e-4

    # Exploration: Gaussian noise added to actor output during training
    noise_std: float = 0.1


class DDPG:
    """Model-based DDPG painting agent.

    Actor:  obs(7ch) + coords(2ch) = 9ch  →  (strokes_per_step * param_dim,)
    Critic: canvas(3) + canvas_next(3) + target(3) + timestep(1) + coords(2)
            = 12ch  →  Q-value scalar
    """

    # Number of input channels for actor and critic (before coord concatenation)
    _OBS_CHANNELS = 7    # canvas(3) + target(3) + timestep(1)
    _COORD_CHANNELS = 2

    def __init__(
        self,
        config: DDPGConfig,
        env_config: PaintEnvConfig,
        renderer,
        device: torch.device,
    ) -> None:
        self.config = config
        self.env_config = env_config
        self.renderer = renderer
        self.device = device

        action_dim = env_config.strokes_per_step * env_config.param_dim

        # Actor: obs + coords → action
        actor_cfg = ActorConfig(
            num_inputs=self._OBS_CHANNELS + self._COORD_CHANNELS,
            num_outputs=action_dim,
            depth=config.actor_depth,
        )
        # Critic: canvas + canvas_next + target + timestep + coords → Q
        critic_cfg = CriticConfig(
            num_inputs=3 + 3 + 3 + 1 + self._COORD_CHANNELS,
            depth=config.critic_depth,
        )

        self.actor  = Actor(actor_cfg).to(device)
        self.critic = Critic(critic_cfg).to(device)

        # Target networks: fresh instances with weights copied, then frozen
        # (deepcopy fails on weight_norm parameters; recreate + load_state_dict instead)
        self.actor_target  = Actor(actor_cfg).to(device)
        self.critic_target = Critic(critic_cfg).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.actor_target.parameters():
            p.requires_grad_(False)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.actor_optim  = torch.optim.Adam(self.actor.parameters(),  lr=config.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)

        self.buffer = ReplayBuffer(config.buffer_capacity)

        # Coord channels: (1, 2, H, W), row-normalized and col-normalized grids
        H = W = env_config.canvas_size
        ys = torch.linspace(0, 1, H)
        xs = torch.linspace(0, 1, W)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H, W) each
        self.coord = torch.stack([grid_y, grid_x], dim=0).unsqueeze(0).to(device)  # (1, 2, H, W)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select_action(self, obs: torch.Tensor, noise: bool = False) -> torch.Tensor:
        """Choose an action for the given observation.

        Args:
            obs:   (B, 7, H, W) from PaintEnv
            noise: if True, add Gaussian exploration noise

        Returns:
            action: (B, action_dim) in [0, 1]
        """
        self.actor.eval()
        with torch.no_grad():
            action = self.actor(self._actor_input(obs))
        self.actor.train()

        if noise:
            action = action + torch.randn_like(action) * self.config.noise_std
            action = action.clamp(0.0, 1.0)
        return action

    def push(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        done: bool,
    ) -> None:
        """Store a transition in the replay buffer."""
        self.buffer.push(obs, action, reward, next_obs, done)

    def update(self) -> tuple[float, float] | None:
        """Sample a minibatch and update actor and critic.

        Returns:
            (policy_loss, critic_loss) as Python floats, or None if the
            buffer is not yet large enough to fill a batch.
        """
        if len(self.buffer) < self.config.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.buffer.sample(
            self.config.batch_size, self.device
        )

        canvas      = obs[:, :3]
        next_canvas = next_obs[:, :3]

        # ── Critic update ────────────────────────────────────────────────
        with torch.no_grad():
            next_actions   = self.actor_target(self._actor_input(next_obs))
            next_canvas_nx = apply_strokes(
                next_actions, next_canvas,
                self.renderer, self.env_config.strokes_per_step, self.env_config.param_dim,
            )
            next_q     = self.critic_target(self._critic_input(next_obs, next_canvas_nx))
            target_q   = rewards + self.config.discount * (1.0 - dones) * next_q

        canvas_next = apply_strokes(
            actions, canvas,
            self.renderer, self.env_config.strokes_per_step, self.env_config.param_dim,
        )
        cur_q       = self.critic(self._critic_input(obs, canvas_next))
        critic_loss = F.mse_loss(cur_q, target_q)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # ── Actor update ─────────────────────────────────────────────────
        new_actions   = self.actor(self._actor_input(obs))
        new_canvas_nx = apply_strokes(
            new_actions, canvas.detach(),
            self.renderer, self.env_config.strokes_per_step, self.env_config.param_dim,
        )
        policy_loss = -self.critic(self._critic_input(obs, new_canvas_nx)).mean()

        self.actor_optim.zero_grad()
        policy_loss.backward()
        self.actor_optim.step()

        # ── Soft target update ───────────────────────────────────────────
        self._soft_update(self.actor_target,  self.actor)
        self._soft_update(self.critic_target, self.critic)

        return policy_loss.item(), critic_loss.item()

    def save(self, path: Path) -> None:
        """Save actor and critic weights to a directory."""
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(),  path / "actor.pt")
        torch.save(self.critic.state_dict(), path / "critic.pt")

    def load(self, path: Path) -> None:
        """Load actor and critic weights from a directory."""
        self.actor.load_state_dict(torch.load(path / "actor.pt",  map_location=self.device, weights_only=True))
        self.critic.load_state_dict(torch.load(path / "critic.pt", map_location=self.device, weights_only=True))
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add_coords(self, x: torch.Tensor) -> torch.Tensor:
        """Append spatial coord channels to a (B, C, H, W) tensor."""
        coords = self.coord.expand(x.shape[0], -1, -1, -1)
        return torch.cat([x, coords], dim=1)

    def _actor_input(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, 7, H, W) → (B, 9, H, W)"""
        return self._add_coords(obs)

    def _critic_input(self, obs: torch.Tensor, canvas_next: torch.Tensor) -> torch.Tensor:
        """Build the 12-channel critic input.

        Args:
            obs:         (B, 7, H, W) — canvas(3) + target(3) + timestep(1)
            canvas_next: (B, 3, H, W) — predicted canvas after action

        Returns:
            (B, 12, H, W)
        """
        canvas   = obs[:, :3]
        target   = obs[:, 3:6]
        timestep = obs[:, 6:7]
        x = torch.cat([canvas, canvas_next, target, timestep], dim=1)  # (B, 10, H, W)
        return self._add_coords(x)

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        tau = self.config.tau
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)
