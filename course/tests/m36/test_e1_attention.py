import pytest
import torch
import torch.nn.functional as F

from pfz.testing import load

ex = load("m36.e1_attention")


def test_causal_mask_for_four_positions():
    expected = torch.tensor(
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool
    )
    mask = ex.causal_mask(4)
    assert mask.dtype == torch.bool and torch.equal(mask, expected)


def test_attention_without_a_mask_matches_pytorch():
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 3, 5, 8, generator=g) for _ in range(3))
    assert torch.allclose(ex.attention(q, k, v), F.scaled_dot_product_attention(q, k, v), atol=1e-5)


def test_attention_with_the_causal_mask_matches_pytorch():
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(2, 4, 6, 16, generator=g) for _ in range(3))
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ex.attention(q, k, v, ex.causal_mask(6)), expected, atol=1e-5)


def test_the_first_position_can_only_see_itself():
    q, k = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
    v = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]])
    out = ex.attention(q, k, v, ex.causal_mask(3))
    assert torch.allclose(out[0, 0], v[0, 0])


def reference(layer, x, n_heads):
    b, t, d = x.shape
    q, k, v = layer.qkv(x).split(d, dim=2)
    q, k, v = (z.view(b, t, n_heads, d // n_heads).transpose(1, 2) for z in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return layer.proj(out.transpose(1, 2).reshape(b, t, d))


def test_the_layer_has_qkv_and_proj():
    layer = ex.CausalSelfAttention(32, 4)
    assert layer.qkv.in_features == 32 and layer.qkv.out_features == 96
    assert layer.proj.in_features == 32 and layer.proj.out_features == 32


@pytest.mark.parametrize("d_model,n_heads", [(32, 4), (48, 3), (16, 1)])
def test_the_layer_matches_pytorch(d_model, n_heads):
    torch.manual_seed(d_model)
    layer = ex.CausalSelfAttention(d_model, n_heads)
    x = torch.randn(3, 7, d_model)
    out = layer(x)
    assert out.shape == x.shape
    with torch.no_grad():
        assert torch.allclose(out, reference(layer, x, n_heads), atol=1e-5)


def test_the_future_cannot_change_the_past():
    torch.manual_seed(0)
    layer = ex.CausalSelfAttention(16, 2)
    x = torch.randn(1, 8, 16)
    changed = x.clone()
    changed[:, 5:] = torch.randn(1, 3, 16)
    a, b = layer(x), layer(changed)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6), "positions 0-4 must not see positions 5-7"
    assert not torch.allclose(a[:, 5:], b[:, 5:])


def test_d_model_must_divide_into_heads():
    with pytest.raises(ValueError):
        ex.CausalSelfAttention(30, 4)


def test_gradients_flow_through_the_layer():
    layer = ex.CausalSelfAttention(16, 2)
    layer(torch.randn(2, 5, 16)).sum().backward()
    assert layer.qkv.weight.grad is not None and layer.proj.weight.grad is not None
