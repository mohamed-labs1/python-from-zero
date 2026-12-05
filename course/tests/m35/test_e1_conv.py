import pytest
import torch
import torch.nn.functional as F
from torch import nn

from pfz.testing import load

ex = load("m35.e1_conv")


@pytest.mark.parametrize(
    "args,expected",
    [
        ((28, 3), 26),
        ((28, 3, 1, 1), 28),
        ((28, 5, 2, 2), 14),
        ((7, 3, 2), 3),
        ((32, 4, 4), 8),
    ],
)
def test_conv_output_size(args, expected):
    assert ex.conv_output_size(*args) == expected


@pytest.mark.parametrize(
    "n,c_in,h,w,c_out,k,stride,padding,bias",
    [
        (2, 1, 8, 8, 4, 3, 1, 0, True),
        (3, 3, 10, 9, 5, 3, 1, 1, True),
        (1, 2, 11, 11, 3, 5, 2, 2, False),
        (2, 4, 7, 7, 2, 1, 1, 0, True),
    ],
)
def test_conv2d_matches_pytorch(n, c_in, h, w, c_out, k, stride, padding, bias):
    g = torch.Generator().manual_seed(n * 100 + k)
    x = torch.randn(n, c_in, h, w, generator=g)
    weight = torch.randn(c_out, c_in, k, k, generator=g)
    b = torch.randn(c_out, generator=g) if bias else None
    expected = F.conv2d(x, weight, b, stride=stride, padding=padding)
    got = ex.conv2d(x, weight, b, stride=stride, padding=padding)
    assert got.shape == expected.shape
    assert torch.allclose(got, expected, atol=1e-4)


def test_conv2d_is_your_own(monkeypatch):
    x, weight = torch.randn(1, 1, 6, 6), torch.randn(2, 1, 3, 3)
    expected = F.conv2d(x, weight)

    def forbidden(*args, **kwargs):
        raise AssertionError("write the convolution yourself, without conv2d or unfold")

    for module, name in [(F, "conv2d"), (torch, "conv2d"), (F, "unfold"), (torch.Tensor, "unfold")]:
        monkeypatch.setattr(module, name, forbidden)
    assert torch.allclose(ex.conv2d(x, weight), expected, atol=1e-5)


def test_a_vertical_edge_detector():
    image = torch.zeros(1, 1, 5, 6)
    image[..., 3:] = 1.0  # dark on the left, bright on the right
    sobel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    out = ex.conv2d(image, sobel)
    assert out.shape == (1, 1, 3, 4)
    assert out[0, 0, 0].tolist() == [0.0, 4.0, 4.0, 0.0], "strongest where the brightness changes"


@pytest.mark.parametrize("shape,size", [((2, 3, 8, 8), 2), ((2, 1, 7, 7), 2), ((1, 2, 9, 12), 3)])
def test_max_pool_matches_pytorch(shape, size):
    x = torch.randn(*shape)
    assert torch.equal(ex.max_pool2d(x, size), F.max_pool2d(x, size))


@pytest.mark.parametrize(
    "c_in,c_out,k,bias", [(1, 32, 3, True), (32, 64, 3, True), (64, 64, 3, False), (3, 16, 5, True)]
)
def test_count_params_matches_conv2d(c_in, c_out, k, bias):
    layer = nn.Conv2d(c_in, c_out, k, bias=bias)
    assert ex.count_params(c_in, c_out, k, bias) == sum(p.numel() for p in layer.parameters())
