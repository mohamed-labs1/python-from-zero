"""Exercise m36-e1: Causal self-attention

Attention is the heart of a transformer. In Module 28 you wrote it in NumPy. Now write the
version inside GPT: batched, with several heads, and *causal*, so each position can only
look at itself and earlier positions. That restriction lets one pass over a sequence train the
model to predict every next token at once, without cheating by looking ahead.

Shapes: B is the batch size, T the sequence length, D the model width (d_model), H the
number of heads, and d = D / H the width of each head.

1. `causal_mask(t)` returns a (t, t) boolean tensor that is True where attention is allowed:
   row i (a position) may attend to columns 0..i (itself and the past). `torch.tril` helps.
2. `attention(q, k, v, mask=None)` computes scaled dot-product attention for tensors of shape
   (..., T, d): scores `q @ k^T / sqrt(d)`; where `mask` is False, set the score to `-inf` (so
   softmax gives it weight 0; `masked_fill` does this); softmax over the last dimension; then
   multiply by `v`.
3. `CausalSelfAttention(d_model, n_heads)` is the layer. In `__init__`, create
   `self.qkv = nn.Linear(d_model, 3 * d_model)`, which makes queries, keys and values in one
   matrix multiply, and `self.proj = nn.Linear(d_model, d_model)`; raise ValueError if
   `d_model` isn't divisible by `n_heads`. In `forward(x)`, with x of shape (B, T, D):
   - split `self.qkv(x)` into q, k and v of shape (B, T, D) each, in that order;
   - reshape each to (B, T, H, d) and transpose to (B, H, T, d), so every head attends on its own;
   - apply your `attention` with `causal_mask(T)`, on the same device as `x`;
   - transpose back, reshape to (B, T, D) (joining the heads side by side) and apply `self.proj`.

The checks compare your layer with PyTorch's own fused attention, using the same weights.

Check your work:  uv run pfz check m36-e1
"""

import math

import torch
from torch import nn


def causal_mask(t: int) -> torch.Tensor:
    raise NotImplementedError("write causal_mask")


def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    raise NotImplementedError("write attention")


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        raise NotImplementedError("create the layers")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("write forward")
