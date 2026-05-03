"""
models.py
Four CNN architectures representing different levels of model capacity.
All models accept a configurable num_classes argument for MNIST (10) and CIFAR-10 (10).
"""

import torch
import torch.nn as nn


def count_params(model):
    """Utility to count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 1. Tiny CNN  (~10k parameters) — lowest capacity
# ---------------------------------------------------------------------------
class TinyCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # always outputs 4x4 regardless of input size
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 64),    # always 256 inputs
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# 2. Small CNN  (~80k parameters) — low-medium capacity
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """
    Three-layer CNN with BatchNorm and Dropout.
    Represents a slightly more expressive model, but still lightweight.
    """
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# 3. MobileNet-style CNN  (~220k parameters) — medium capacity
# ---------------------------------------------------------------------------
class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution block used in MobileNet-style architectures."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(),
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class MobileNetStyleCNN(nn.Module):
    """
    Lightweight CNN using depthwise separable convolutions (MobileNet-inspired).
    Designed to be efficient while maintaining reasonable representational power.
    """
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Standard conv entry point
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(),

            # Depthwise separable blocks
            DepthwiseSeparableConv(32, 64, stride=2),
            DepthwiseSeparableConv(64, 128, stride=2),
            DepthwiseSeparableConv(128, 128, stride=1),
            DepthwiseSeparableConv(128, 256, stride=2),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# 4. Baseline CNN  (~1.2M parameters) — reference model (higher capacity)
# ---------------------------------------------------------------------------
class BaselineCNN(nn.Module):
    """
    Larger VGG-style reference architecture. Used as a performance upper bound.
    Helps determine how much of the baseline performance gap can be closed
    via augmentation in smaller models.
    """
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# Model factory — convenient single entry point
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "tiny":       TinyCNN,
    "small":      SmallCNN,
    "mobilenet":  MobileNetStyleCNN,
    "baseline":   BaselineCNN,
}


def get_model(name: str, in_channels: int = 1, num_classes: int = 10) -> nn.Module:
    """
    Returns an instantiated model by name.

    Args:
        name:        One of 'tiny', 'small', 'mobilenet', 'baseline'
        in_channels: 1 for MNIST (grayscale), 3 for CIFAR-10 (RGB)
        num_classes: 10 for both MNIST and CIFAR-10

    Example:
        model = get_model('tiny', in_channels=3)
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](in_channels=in_channels, num_classes=num_classes)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    configs = [
        ("tiny",      1),
        ("small",     1),
        ("mobilenet", 3),
        ("baseline",  3),
    ]

    print(f"{'Model':<15} {'Params':>10}")
    print("-" * 27)
    for name, ch in configs:
        m = get_model(name, in_channels=ch)
        print(f"{name:<15} {count_params(m):>10,}")
