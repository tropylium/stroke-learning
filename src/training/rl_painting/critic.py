"""Critic network for the RL painting agent.

ResNet backbone with weight_norm (no BatchNorm) and TReLU activations.
No output activation — returns raw Q-value scalar.

Input:  (B, num_inputs, H, W)  — canvas (3) + canvas_next (3) + target (3)
                                   + timestep (1) + coords (2) = 12ch
Output: (B, 1)                 — Q-value estimate
"""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel
from torch.nn.utils import weight_norm


class CriticConfig(BaseModel):
    num_inputs: int
    depth: Literal[18, 34, 50, 101, 152] = 18


# ── TReLU ─────────────────────────────────────────────────────────────────────

class TReLU(nn.Module):
    """Thresholded ReLU with a learnable threshold: ReLU(x - α) + α."""

    def __init__(self) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x - self.alpha) + self.alpha


# ── ResNet building blocks (weight_norm, no BatchNorm) ────────────────────────

def _conv3x3_wn(in_planes: int, out_planes: int, stride: int = 1) -> nn.Module:
    return weight_norm(
        nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=True)
    )


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _conv3x3_wn(in_planes, planes, stride)
        self.conv2 = _conv3x3_wn(planes, planes)
        self.relu1 = TReLU()
        self.relu2 = TReLU()
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                weight_norm(nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=True)),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.conv1(x))
        out = self.conv2(out)
        out += self.shortcut(x)
        return self.relu2(out)


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = weight_norm(nn.Conv2d(in_planes, planes, kernel_size=1, bias=True))
        self.conv2 = weight_norm(nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=True))
        self.conv3 = weight_norm(nn.Conv2d(planes, planes * 4, kernel_size=1, bias=True))
        self.relu1 = TReLU()
        self.relu2 = TReLU()
        self.relu3 = TReLU()
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * 4:
            self.shortcut = nn.Sequential(
                weight_norm(nn.Conv2d(in_planes, planes * 4, kernel_size=1, stride=stride, bias=True)),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        out = self.conv3(out)
        out += self.shortcut(x)
        return self.relu3(out)


_DEPTH_CFG = {
    18:  (_BasicBlock, [2, 2, 2, 2]),
    34:  (_BasicBlock, [3, 4, 6, 3]),
    50:  (_Bottleneck, [3, 4, 6, 3]),
    101: (_Bottleneck, [3, 4, 23, 3]),
    152: (_Bottleneck, [3, 8, 36, 3]),
}


# ── Critic ────────────────────────────────────────────────────────────────────

class Critic(nn.Module):
    def __init__(self, config: CriticConfig) -> None:
        super().__init__()
        self.config = config
        block, num_blocks = _DEPTH_CFG[config.depth]

        self._in_planes = 64
        self.conv1 = _conv3x3_wn(config.num_inputs, 64, stride=2)
        self.relu1 = TReLU()
        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=2)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * block.expansion, 1)

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self._in_planes, planes, s))
            self._in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
