"""Exercise m35-e2: Design a small CNN

Design a convolutional network for Fashion-MNIST, check it can learn at all, and write the
data augmentation that helps it generalize.

1. `SmallCNN` takes images of shape (N, 1, 28, 28) and returns (N, 10) logits. Give it at
   least two `nn.Conv2d` layers and keep it under 100,000 parameters. A good pattern is
   repeated blocks of Conv2d (3 x 3, padding 1), BatchNorm2d and ReLU, with a MaxPool2d(2) after
   some blocks to halve the image size, then `nn.AdaptiveAvgPool2d(1)` (the average of each
   feature map) and one Linear layer.
2. `overfit_one_batch(model, x, y, steps=200, lr=1e-2)` trains the model on a single batch,
   over and over, with Adam and cross-entropy, and returns the final loss as a float. A
   healthy network can memorize 64 examples almost perfectly. If yours can't, there's a bug
   somewhere: a wrong shape, a missing `zero_grad()`, a layer that isn't connected. This check
   takes seconds, which is why experienced practitioners run it before every long training run.
3. `augment(x, generator=None)` returns a randomly altered copy of a batch, so the network
   never sees exactly the same image twice. Mirror each image left to right with probability
   0.5, then shift it by a random whole number of pixels from -2 to 2, separately up/down
   and left/right, filling the gap with zeros. Each image gets its own random choices. Take
   all randomness from `torch.rand(..., generator=generator)` or
   `torch.randint(..., generator=generator)`, so that the same generator seed gives the same
   result. Keep the shape and dtype.

Check your work:  uv run pfz check m35-e2
"""

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        raise NotImplementedError("design your network")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("write forward")


def overfit_one_batch(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 200, lr: float = 1e-2
) -> float:
    raise NotImplementedError("write overfit_one_batch")


def augment(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    raise NotImplementedError("write augment")
