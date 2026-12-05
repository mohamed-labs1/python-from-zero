"""Exercise m35-e1: Convolution from scratch

A convolutional layer slides small filters across an image. At each position it multiplies the
filter by the patch of image under it and adds everything up: one number in the output for each
filter and position. Write it yourself, then compare with PyTorch's version.

Shapes follow PyTorch's convention: images are (N, C, H, W): batch, channels, height, width.

1. `conv_output_size(size, kernel, stride=1, padding=0)` returns the output height (or width):
   `(size + 2 * padding - kernel) // stride + 1`. Work through one example by hand to see why.
2. `conv2d(x, weight, bias=None, stride=1, padding=0)` takes images `x` of shape
   (N, C_in, H, W) and filters `weight` of shape (C_out, C_in, K, K), and returns
   (N, C_out, H_out, W_out). First add `padding` rows and columns of zeros on every side
   (`torch.nn.functional.pad(x, (padding, padding, padding, padding))`). Then for each output
   position (i, j), take the patch `x[:, :, i*stride : i*stride+K, j*stride : j*stride+K]`, of
   shape (N, C_in, K, K), and combine it with every filter at once:
   `torch.einsum("nchw,ochw->no", patch, weight)` gives (N, C_out). Add `bias` (shape (C_out,))
   if there is one. Don't use `F.conv2d`, `nn.Conv2d` or `unfold`: the point is to see how
   it works.
3. `max_pool2d(x, size=2)` splits each image into non-overlapping size x size squares and keeps
   the largest value of each, ignoring leftover rows and columns at the edges, so a 7 x 7 image
   becomes 3 x 3. A neat way: crop to a multiple of `size`, reshape to
   (N, C, H // size, size, W // size, size), and take `amax` over the two `size` dimensions.
4. `count_params(in_channels, out_channels, kernel, bias=True)` returns how many numbers a
   `nn.Conv2d` with those settings learns. Each filter has `in_channels * kernel * kernel`
   weights, and there's one bias per filter.

Check your work:  uv run pfz check m35-e1
"""

import torch
import torch.nn.functional as F


def conv_output_size(size: int, kernel: int, stride: int = 1, padding: int = 0) -> int:
    raise NotImplementedError("write conv_output_size")


def conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
) -> torch.Tensor:
    raise NotImplementedError("write conv2d")


def max_pool2d(x: torch.Tensor, size: int = 2) -> torch.Tensor:
    raise NotImplementedError("write max_pool2d")


def count_params(in_channels: int, out_channels: int, kernel: int, bias: bool = True) -> int:
    raise NotImplementedError("write count_params")
