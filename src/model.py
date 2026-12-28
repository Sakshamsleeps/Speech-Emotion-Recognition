"""Small 4-block 2D CNN for log-mel speech emotion classification."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data import EMOTIONS


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Create one Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class EmotionCNN(nn.Module):
    """4-block CNN over (batch, 1, 64, 301) log-mel spectrograms."""

    def __init__(self, num_classes: int = len(EMOTIONS), dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(1, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw class logits of shape (batch, num_classes)."""
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = EmotionCNN()
    n_params = count_parameters(net)
    dummy = torch.zeros(2, 1, 64, 301)
    out = net(dummy)
    print(f"EmotionCNN trainable parameters: {n_params:,}")
    print(f"Output shape for (2, 1, 64, 301): {tuple(out.shape)}")
