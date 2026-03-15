"""Ring-buffer replay buffer for DDPG.

Stores transitions as CPU tensors (pre-allocated after the first push).
Buffers are lazily initialized so shapes don't need to be known at construction.
"""

import torch
from torch import Tensor


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._ptr = 0
        self._size = 0

        # Lazily initialized on first push
        self._obs: Tensor | None = None
        self._actions: Tensor | None = None
        self._rewards: Tensor | None = None
        self._next_obs: Tensor | None = None
        self._dones: Tensor | None = None

    def _init(self, obs: Tensor, action: Tensor) -> None:
        self._obs      = torch.zeros(self.capacity, *obs.shape[1:])
        self._actions  = torch.zeros(self.capacity, *action.shape[1:])
        self._rewards  = torch.zeros(self.capacity, 1)
        self._next_obs = torch.zeros(self.capacity, *obs.shape[1:])
        self._dones    = torch.zeros(self.capacity, 1)

    def push(
        self,
        obs: Tensor,       # (B, C, H, W)
        action: Tensor,    # (B, action_dim)
        reward: Tensor,    # (B,)
        next_obs: Tensor,  # (B, C, H, W)
        done: bool,
    ) -> None:
        obs      = obs.detach().cpu()
        action   = action.detach().cpu()
        reward   = reward.detach().cpu()
        next_obs = next_obs.detach().cpu()

        if self._obs is None:
            self._init(obs, action)

        B = obs.shape[0]
        done_val = float(done)
        for i in range(B):
            self._obs[self._ptr]      = obs[i]
            self._actions[self._ptr]  = action[i]
            self._rewards[self._ptr]  = reward[i]
            self._next_obs[self._ptr] = next_obs[i]
            self._dones[self._ptr]    = done_val
            self._ptr  = (self._ptr + 1) % self.capacity
            self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        """Sample a random minibatch.

        Returns:
            (obs, action, reward, next_obs, done) each on device.
            reward: (B, 1), done: (B, 1)
        """
        assert self._size > 0, "Cannot sample from an empty replay buffer"
        idx = torch.randint(0, self._size, (batch_size,))
        return (
            self._obs[idx].to(device),
            self._actions[idx].to(device),
            self._rewards[idx].to(device),
            self._next_obs[idx].to(device),
            self._dones[idx].to(device),
        )

    def __len__(self) -> int:
        return self._size
