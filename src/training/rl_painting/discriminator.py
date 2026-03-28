"""WGAN-GP discriminator for perceptual reward in the RL painting task.

The discriminator judges (target, canvas) pairs:
  - Real: [target, target]  — a canvas that perfectly matches the target
  - Fake: [target, canvas]  — the current canvas paired with its target

Two instances are maintained:
  - netD:        trained every update step
  - target_netD: soft-updated from netD (tau=0.001), used for reward computation

This mirrors the actor/critic target network pattern and provides a stable,
slowly-drifting reward signal rather than one that thrashes with every D update.

Reward for a transition: target_netD([target, canvas1]) - target_netD([target, canvas0])
i.e. the improvement in discriminator score after applying the action.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel
from torch import autograd
from torch.nn.utils import weight_norm


class DiscriminatorConfig(BaseModel):
    gradient_penalty_lambda: float = 10.0
    lr: float = 3e-4
    tau: float = 0.001


# ── Architecture ──────────────────────────────────────────────────────────────

class TReLU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x - self.alpha) + self.alpha


class Discriminator(nn.Module):
    """Convolutional discriminator operating on (target, canvas) image pairs.

    Input:  (B, 6, H, W)  — target (3ch) concatenated with canvas (3ch)
    Output: (B, 1)        — Wasserstein critic score (higher = more real)
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv0 = weight_norm(nn.Conv2d(6,   16,  5, stride=2, padding=2))
        self.conv1 = weight_norm(nn.Conv2d(16,  32,  5, stride=2, padding=2))
        self.conv2 = weight_norm(nn.Conv2d(32,  64,  5, stride=2, padding=2))
        self.conv3 = weight_norm(nn.Conv2d(64,  128, 5, stride=2, padding=2))
        self.conv4 = weight_norm(nn.Conv2d(128, 1,   5, stride=2, padding=2))
        self.relu0 = TReLU()
        self.relu1 = TReLU()
        self.relu2 = TReLU()
        self.relu3 = TReLU()
        self.pool  = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu0(self.conv0(x))
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.relu3(self.conv3(x))
        x = self.conv4(x)
        x = self.pool(x)
        return x.view(-1, 1)


# ── GANReward ─────────────────────────────────────────────────────────────────

class GANReward:
    """Manages training and reward computation for the WGAN discriminator."""

    def __init__(self, config: DiscriminatorConfig, device: torch.device) -> None:
        self.config = config
        self.device = device

        self.netD        = Discriminator().to(device)
        self.target_netD = Discriminator().to(device)
        self.target_netD.load_state_dict(self.netD.state_dict())
        for p in self.target_netD.parameters():
            p.requires_grad_(False)

        self.optim = torch.optim.Adam(
            self.netD.parameters(), lr=config.lr, betas=(0.5, 0.999)
        )

    def update(
        self, canvas: torch.Tensor, target: torch.Tensor
    ) -> tuple[float, float, float]:
        """Train netD one step and soft-update target_netD.

        Args:
            canvas: (B, 3, H, W) float [0, 1] — current canvas (fake)
            target: (B, 3, H, W) float [0, 1] — target image

        Returns:
            (d_fake, d_real, gradient_penalty) as Python floats
        """
        canvas = canvas.detach()
        target = target.detach()

        fake = torch.cat([target, canvas], dim=1)   # [target, canvas]
        real = torch.cat([target, target], dim=1)   # [target, target]

        D_fake = self.netD(fake)
        D_real = self.netD(real)
        gp     = self._gradient_penalty(real, fake)

        loss = D_fake.mean() - D_real.mean() + gp
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        self._soft_update()
        return D_fake.mean().item(), D_real.mean().item(), gp.item()

    def reward(
        self,
        canvas_before: torch.Tensor,
        canvas_after: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Differential discriminator reward: improvement in Wasserstein score.

        Args:
            canvas_before: (B, 3, H, W) float [0, 1] — canvas before the action
            canvas_after:  (B, 3, H, W) float [0, 1] — canvas after the action
            target:        (B, 3, H, W) float [0, 1] — target image

        Returns:
            (B, 1) score_after - score_before  (positive = canvas improved)
        """
        score_after  = self.target_netD(torch.cat([target, canvas_after],  dim=1))
        score_before = self.target_netD(torch.cat([target, canvas_before], dim=1))
        return score_after - score_before

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.netD.state_dict(), path / "discriminator.pt")

    def load(self, path: Path) -> None:
        self.netD.load_state_dict(
            torch.load(path / "discriminator.pt", map_location=self.device, weights_only=True)
        )
        self.target_netD.load_state_dict(self.netD.state_dict())

    # ------------------------------------------------------------------

    def _gradient_penalty(
        self, real: torch.Tensor, fake: torch.Tensor
    ) -> torch.Tensor:
        B = real.shape[0]
        alpha = torch.rand(B, 1, 1, 1, device=self.device)
        interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
        d_interpolates = self.netD(interpolates)
        gradients = autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True,
        )[0]
        gradients = gradients.view(B, -1)
        return self.config.gradient_penalty_lambda * ((gradients.norm(2, dim=1) - 1) ** 2).mean()

    def _soft_update(self) -> None:
        tau = self.config.tau
        for tp, sp in zip(self.target_netD.parameters(), self.netD.parameters()):
            tp.data.mul_(1 - tau).add_(sp.data, alpha=tau)
