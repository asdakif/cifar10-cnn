"""
CNN model for CIFAR-10 classification.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )

    def forward(self, x):
        return self.block(x)


class CIFAR10CNN(nn.Module):
    """
    Three-block CNN for CIFAR-10.
    Input:  (B, 3, 32, 32)
    Output: (B, 10)
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 64),    # -> (B, 64, 16, 16)
            ConvBlock(64, 128),  # -> (B, 128, 8, 8)
            ConvBlock(128, 256), # -> (B, 256, 4, 4)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_model():
    return CIFAR10CNN()
