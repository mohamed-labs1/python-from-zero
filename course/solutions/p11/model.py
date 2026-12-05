"""The network, and the numbers needed to prepare its input."""

import torch
from torch import nn

CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# The mean and standard deviation of every pixel in the training images, scaled to 0..1.
MEAN = 0.2860
STD = 0.3530


def prepare(images: torch.Tensor) -> torch.Tensor:
    """uint8 images (N, 28, 28) -> normalized floats (N, 1, 28, 28), the model's input."""
    return ((images.float() / 255.0 - MEAN) / STD).unsqueeze(1)


def block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()
    )


def build_model() -> nn.Module:
    return nn.Sequential(
        block(1, 32),
        block(32, 32),
        nn.MaxPool2d(2),  # 32 x 14 x 14
        block(32, 64),
        block(64, 64),
        nn.MaxPool2d(2),  # 64 x 7 x 7
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 10),
    )
