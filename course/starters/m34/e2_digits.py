"""Exercise m34-e2: The digits network, in PyTorch

In Project 9 you built a network for the 8 x 8 handwritten digits from scratch in NumPy,
forward pass, backward pass and all. Build it again in PyTorch, which does the calculus for
you and can run on your GPU.

`X` is a float32 tensor of shape (N, 64), pixels scaled to 0..1, and `y` an int64 tensor of
labels from 0 to 9.

1. `make_model(hidden=64)` returns an `nn.Sequential` of a Linear layer from 64 inputs to
   `hidden` units, a ReLU, and a Linear layer to 10 outputs: one score, or *logit*, per digit.
   Don't end with a softmax: `nn.CrossEntropyLoss` applies it for you, more accurately.
2. `train(model, X, y, epochs=30, lr=1e-3, batch_size=64, seed=0, device="cpu")` trains with
   `torch.optim.AdamW` and `nn.CrossEntropyLoss` on mini-batches, in an order shuffled afresh
   every epoch (a `DataLoader` over a `TensorDataset` with `shuffle=True` does this). Call
   `torch.manual_seed(seed)` first, so that the shuffling, and so the whole training run, can
   be repeated exactly. (The model's starting weights were already chosen when it was made.)
   Move the model and each batch to `device`. Return the average training loss of each
   epoch, as a list of floats.
3. `accuracy(model, X, y, device="cpu")` returns the fraction of rows whose highest logit is the
   right digit, as a float. Switch the model to evaluation mode with `model.eval()` and turn
   off gradient tracking with `torch.no_grad()`: it's faster and uses less memory.
4. `predict_proba(model, X)` returns softmax probabilities, shape (N, 10), on the CPU, each row
   summing to 1.

When the checks pass, run the file to train on the CPU and on your GPU. For a network this
small, the GPU may well be *slower*: copying data to it and starting each calculation has a
fixed cost that a tiny model can't make up for. GPUs shine on big models, as you'll see in
Module 35.

Check your work:  uv run pfz check m34-e2
"""

import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pfz.data import digits_split


def make_model(hidden: int = 64) -> nn.Module:
    raise NotImplementedError("write make_model")


def train(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 0,
    device: str = "cpu",
) -> list[float]:
    raise NotImplementedError("write train")


def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor, device: str = "cpu") -> float:
    raise NotImplementedError("write accuracy")


def predict_proba(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("write predict_proba")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = (torch.from_numpy(a) for a in digits_split())
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        model = make_model()
        start = time.perf_counter()
        losses = train(model, X_train, y_train, device=device)
        print(
            f"{device}: {time.perf_counter() - start:.1f} s, final loss {losses[-1]:.3f}, "
            f"test accuracy {accuracy(model, X_test, y_test, device=device):.3f}"
        )
