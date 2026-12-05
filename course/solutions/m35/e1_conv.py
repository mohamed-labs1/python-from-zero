"""Reference solution for m35-e1: Convolution from scratch."""

import torch
import torch.nn.functional as F


def conv_output_size(size: int, kernel: int, stride: int = 1, padding: int = 0) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
) -> torch.Tensor:
    n, _, h, w = x.shape
    c_out, _, k, _ = weight.shape
    if padding:
        x = F.pad(x, (padding, padding, padding, padding))
    h_out = conv_output_size(h, k, stride, padding)
    w_out = conv_output_size(w, k, stride, padding)
    out = x.new_zeros(n, c_out, h_out, w_out)
    for i in range(h_out):
        for j in range(w_out):
            patch = x[:, :, i * stride : i * stride + k, j * stride : j * stride + k]
            out[:, :, i, j] = torch.einsum("nchw,ochw->no", patch, weight)
    if bias is not None:
        out += bias.view(1, -1, 1, 1)
    return out


def max_pool2d(x: torch.Tensor, size: int = 2) -> torch.Tensor:
    n, c, h, w = x.shape
    h2, w2 = h // size, w // size
    x = x[:, :, : h2 * size, : w2 * size]
    return x.reshape(n, c, h2, size, w2, size).amax(dim=(3, 5))


def count_params(in_channels: int, out_channels: int, kernel: int, bias: bool = True) -> int:
    return out_channels * in_channels * kernel * kernel + (out_channels if bias else 0)
