"""DDPG agent for the RL painting task.

Model-based variant: the critic receives the predicted next canvas
(canvas_next = renderer(action) composited onto canvas) alongside the current
state, giving it direct visual access to the consequence of each action.

Coordinate channels are precomputed once and appended to all network inputs,
providing spatial awareness without any runtime overhead.

When a GANReward instance is provided, the discriminator is trained each update
step and its score replaces the L2 reward as the critic training signal,
following the original Learning to Paint paper.
"""

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel

from src.training.rl_painting.actor import Actor, ActorConfig
from src.training.rl_painting.critic import Critic, CriticConfig
from src.training.rl_painting.discriminator import GANReward
from src.training.rl_painting.env import PaintEnvConfig
from src.training.rl_painting.replay_buffer import ReplayBuffer
from src.training.rl_painting.renderer import apply_strokes


class DDPGConfig(BaseModel):
    # Network architecture
    actor_depth: Literal[18, 34, 50, 101, 152] = 18
    critic_depth: Literal[18, 34, 50, 101, 152] = 18

    # DDPG hyperparameters
    tau: float = 0.001           # Polyak soft-update rate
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

    _OBS_CHANNELS   = 7   # canvas(3) + target(3) + timestep(1)
    _COORD_CHANNELS = 2

    def __init__(
        self,
        config: DDPGConfig,
        env_config: PaintEnvConfig,
        renderer,
        device: torch.device,
        gan_reward: GANReward | None = None,
    ) -> None:
        self.config     = config
        self.env_config = env_config
        self.renderer   = renderer
        self.device     = device
        self.gan_reward = gan_reward

        action_dim = env_config.strokes_per_step * env_config.param_dim

        actor_cfg = ActorConfig(
            num_inputs=self._OBS_CHANNELS + self._COORD_CHANNELS,
            num_outputs=action_dim,
            depth=config.actor_depth,
        )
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

        # Coord channels: (1, 2, H, W)
        H = W = env_config.canvas_size
        ys = torch.linspace(0, 1, H)
        xs = torch.linspace(0, 1, W)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.coord = torch.stack([grid_y, grid_x], dim=0).unsqueeze(0).to(device)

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
            action = (action + torch.randn_like(action) * self.config.noise_std).clamp(0.0, 1.0)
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

    def update(self) -> dict | None:
        """Sample a minibatch and update all networks.

        Returns:
            Dict of scalar metrics, or None if the buffer is not yet full enough.
        """
        if len(self.buffer) < self.config.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.buffer.sample(
            self.config.batch_size, self.device
        )

        canvas      = obs[:, :3]
        target      = obs[:, 3:6]
        next_canvas = next_obs[:, :3]
        next_target = next_obs[:, 3:6]

        # ── Apply strokes to get predicted next canvases ─────────────────
        canvas_next = apply_strokes(
            actions, canvas,
            self.renderer, self.env_config.strokes_per_step, self.env_config.param_dim,
        )

        with torch.no_grad():
            next_actions   = self.actor_target(self._actor_input(next_obs))
            next_canvas_nx = apply_strokes(
                next_actions, next_canvas,
                self.renderer, self.env_config.strokes_per_step, self.env_config.param_dim,
            )

        # ── Discriminator update + GAN reward ────────────────────────────
        metrics = {}
        if self.gan_reward is not None:
            d_fake, d_real, gp = self.gan_reward.update(canvas_next.detach(), target)
            metrics.update({"d_fake": d_fake, "d_real": d_real, "grad_penalty": gp})

            with torch.no_grad():
                # Immediate GAN reward: improvement in discriminator score
                gan_r_cur  = self.gan_reward.reward(canvas_next, target)
                gan_r_next = self.gan_reward.reward(next_canvas_nx, next_target)

            # Critic target uses GAN reward as the primary signal
            # (matching the original paper; stored L2 rewards used for logging only)
            with torch.no_grad():
                next_q   = self.critic_target(self._critic_input(next_obs, next_canvas_nx))
                target_q = gan_r_cur + self.config.discount * (1.0 - dones) * (next_q + gan_r_next)

            cur_q = self.critic(self._critic_input(obs, canvas_next))
            metrics["gan_reward"] = gan_r_cur.mean().item()
        else:
            with torch.no_grad():
                next_q   = self.critic_target(self._critic_input(next_obs, next_canvas_nx))
                target_q = rewards + self.config.discount * (1.0 - dones) * next_q

            cur_q = self.critic(self._critic_input(obs, canvas_next))

        # ── Critic update ────────────────────────────────────────────────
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
        # Actor maximizes Q + immediate GAN reward (if available)
        q_actor = self.critic(self._critic_input(obs, new_canvas_nx))
        if self.gan_reward is not None:
            q_actor = q_actor + self.gan_reward.reward(new_canvas_nx, target)
        policy_loss = -q_actor.mean()

        self.actor_optim.zero_grad()
        policy_loss.backward()
        self.actor_optim.step()

        # ── Soft target updates ──────────────────────────────────────────
        self._soft_update(self.actor_target,  self.actor)
        self._soft_update(self.critic_target, self.critic)

        metrics.update({"policy_loss": policy_loss.item(), "critic_loss": critic_loss.item()})
        return metrics

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(),  path / "actor.pt")
        torch.save(self.critic.state_dict(), path / "critic.pt")
        if self.gan_reward is not None:
            self.gan_reward.save(path)

    def load(self, path: Path) -> None:
        self.actor.load_state_dict(torch.load(path / "actor.pt",   map_location=self.device, weights_only=True))
        self.critic.load_state_dict(torch.load(path / "critic.pt", map_location=self.device, weights_only=True))
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        if self.gan_reward is not None:
            self.gan_reward.load(path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add_coords(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.coord.expand(x.shape[0], -1, -1, -1)], dim=1)

    def _actor_input(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, 7, H, W) → (B, 9, H, W)"""
        return self._add_coords(obs)

    def _critic_input(self, obs: torch.Tensor, canvas_next: torch.Tensor) -> torch.Tensor:
        """(B, 7, H, W) + (B, 3, H, W) → (B, 12, H, W)"""
        canvas   = obs[:, :3]
        target   = obs[:, 3:6]
        timestep = obs[:, 6:7]
        return self._add_coords(torch.cat([canvas, canvas_next, target, timestep], dim=1))

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        tau = self.config.tau
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)
