from math import ceil

import torch
import torch.nn as nn

BASE_MODEL = [
    # [expand, channels, repeats, stride, kernel_size]
    [1, 16, 1, 1, 3],
    [6, 24, 2, 2, 3],
    [6, 40, 2, 2, 5],
    [6, 80, 3, 2, 3],
    [6, 112, 3, 1, 5],
    [6, 192, 4, 2, 5],
    [6, 320, 1, 1, 3],
]

VARIANTS = {
    # width multiplier, depth multiplier, resolution, dropout
    "b0": (1.0, 1.0, 224, 0.2),
    "b1": (1.0, 1.1, 240, 0.2),
    "b2": (1.1, 1.2, 260, 0.3),
    "b3": (1.2, 1.4, 300, 0.3),
    "b4": (1.4, 1.8, 380, 0.4),
    "b5": (1.6, 2.2, 456, 0.4),
    "b6": (1.8, 2.6, 528, 0.5),
    "b7": (2.0, 3.1, 600, 0.5),
}


def round_channels(channels, width_factor):
    scaled = channels * width_factor
    rounded = max(8, int(scaled + 4) // 8 * 8)
    # Avoid reducing the target width by more than 10%.
    return rounded + 8 if rounded < 0.9 * scaled else rounded


class CNNBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, stride, padding, groups=1
    ):
        super().__init__()
        self.cnn = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.silu = nn.SiLU()

    def forward(self, x):
        return self.silu(self.bn(self.cnn(x)))


class SqueezeExcitation(nn.Module):
    def __init__(self, in_channels, reduced_dim):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, reduced_dim, 1),
            nn.SiLU(),
            nn.Conv2d(reduced_dim, in_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class InvertedResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        expand_ratio,
        reduction=4,
        survival_prob=0.8,
    ):
        super().__init__()
        self.survival_prob = survival_prob
        self.use_residual = in_channels == out_channels and stride == 1
        hidden_dim = in_channels * expand_ratio
        self.expand = in_channels != hidden_dim
        reduced_dim = max(1, in_channels // reduction)

        if self.expand:
            self.expand_conv = CNNBlock(
                in_channels,
                hidden_dim,
                kernel_size=1,
                stride=1,
                padding=0,
            )

        self.conv = nn.Sequential(
            CNNBlock(
                hidden_dim,
                hidden_dim,
                kernel_size,
                stride,
                padding,
                groups=hidden_dim,
            ),
            SqueezeExcitation(hidden_dim, reduced_dim),
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def stochastic_depth(self, x):
        if not self.training or self.survival_prob == 1:
            return x

        keep = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < self.survival_prob

        return x * keep / self.survival_prob

    def forward(self, inputs):
        x = self.expand_conv(inputs) if self.expand else inputs

        x = self.conv(x)
        if self.use_residual:
            x = inputs + self.stochastic_depth(x)
        return x


class EfficientNet(nn.Module):
    def __init__(self, version="b0", num_classes=1000):
        super().__init__()
        width, depth, self.resolution, dropout = VARIANTS[version]
        last_channels = round_channels(1280, width)
        self.features = self.create_features(width, depth, last_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(last_channels, num_classes),
        )

    def create_features(self, width, depth, last_channels):
        in_channels = round_channels(32, width)
        features = [CNNBlock(3, in_channels, 3, stride=2, padding=1)]
        total_blocks = sum(ceil(repeats * depth) for _, _, repeats, _, _ in BASE_MODEL)
        block_index = 0

        for expand_ratio, channels, repeats, stride, kernel_size in BASE_MODEL:
            out_channels = round_channels(channels, width)
            for repeat in range(ceil(repeats * depth)):
                # Deeper residual branches are dropped more often during training.
                drop_rate = 0.2 * block_index / total_blocks
                features.append(
                    InvertedResidualBlock(
                        in_channels,
                        out_channels,
                        expand_ratio=expand_ratio,
                        stride=stride if repeat == 0 else 1,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                        survival_prob=1 - drop_rate,
                    )
                )
                in_channels = out_channels
                block_index += 1

        features.append(
            CNNBlock(in_channels, last_channels, kernel_size=1, stride=1, padding=0)
        )
        return nn.Sequential(*features)

    def forward(self, x):
        x = self.pool(self.features(x))
        return self.classifier(torch.flatten(x, start_dim=1))
