import torch
import torch.nn as nn
import torch.nn.functional as F


class StrokeCNN(nn.Module):
    def __init__(
        self, stroke_param_dim: int, image_size: int, image_channels: int
    ) -> None:
        super().__init__()
        self.stroke_param_dim = stroke_param_dim
        self.image_size = image_size
        self.image_channels = image_channels

        self.fc1 = nn.Linear(stroke_param_dim, 512)
        self.fc2 = nn.Linear(512, 1024)
        self.in1d2 = nn.InstanceNorm1d(1024)

        self.fc3 = nn.Linear(1024, 2048)
        self.in1d3 = nn.InstanceNorm1d(2048)

        self.fc4 = nn.Linear(2048, 4096)
        self.in1d4 = nn.InstanceNorm1d(4096)

        self.conv1 = nn.Conv2d(16, 32, 3, 1, 1)
        self.in2d1 = nn.InstanceNorm2d(32)

        self.conv2 = nn.Conv2d(32, 32, 3, 1, 1)

        self.conv3 = nn.Conv2d(8, 16, 3, 1, 1)
        self.in2d3 = nn.InstanceNorm2d(16)

        self.conv4 = nn.Conv2d(16, 16, 3, 1, 1)

        self.conv5 = nn.Conv2d(4, 8, 3, 1, 1)
        self.in2d5 = nn.InstanceNorm2d(8)

        self.conv6 = nn.Conv2d(8, 4 * self.image_channels, 3, 1, 1)

        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        x = F.silu(self.fc1(x))
        x = F.silu(self.in1d2(self.fc2(x)))
        x = F.silu(self.in1d3(self.fc3(x)))
        x = F.silu(self.in1d4(self.fc4(x)))
        x = x.view(-1, 16, 16, 16)
        x = F.silu(self.in2d1(self.conv1(x)))
        x = self.pixel_shuffle(self.conv2(x))
        x = F.silu(self.in2d3(self.conv3(x)))
        x = self.pixel_shuffle(self.conv4(x))
        x = F.silu(self.in2d5(self.conv5(x)))
        x = self.pixel_shuffle(self.conv6(x))
        x = torch.sigmoid(x)
        return x
