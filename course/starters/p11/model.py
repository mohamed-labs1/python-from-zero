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

# Calculate these from the training images (scaled to 0..1), then write them in.
MEAN = 0.0
STD = 1.0


def prepare(images: torch.Tensor) -> torch.Tensor:
    """uint8 images (N, 28, 28) -> normalized floats (N, 1, 28, 28), the model's input."""
    raise NotImplementedError("write prepare")


def build_model() -> nn.Module:
    raise NotImplementedError("design your network")
