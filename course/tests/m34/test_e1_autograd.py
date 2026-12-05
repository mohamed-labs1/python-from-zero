import pytest
import torch

from pfz.testing import load

ex = load("m34.e1_autograd")


@pytest.fixture
def data():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(50, 4, generator=g, dtype=torch.float64)
    y = torch.randn(50, generator=g, dtype=torch.float64)
    w = torch.randn(4, generator=g, dtype=torch.float64)
    b = torch.tensor(0.3, dtype=torch.float64)
    return x, y, w, b


def loss_fn(x, y):
    return lambda w, b: ((x @ w + b - y) ** 2).mean()


def test_manual_gradients_have_the_right_shapes(data):
    dw, db = ex.manual_grads(*data)
    assert dw.shape == (4,) and db.shape == ()


def test_manual_gradients_match_autograd(data):
    dw, db = ex.manual_grads(*data)
    aw, ab = ex.autograd_grads(*data)
    assert torch.allclose(dw, aw) and torch.allclose(db, ab)


def test_autograd_grads_does_not_touch_the_inputs(data):
    x, y, w, b = data
    before = w.clone()
    ex.autograd_grads(x, y, w, b)
    assert not w.requires_grad and not b.requires_grad, "work on copies of w and b"
    assert torch.equal(w, before)


def test_autograd_grads_are_correct(data):
    x, y, w, b = data
    aw, ab = ex.autograd_grads(x, y, w, b)
    err = x @ w + b - y
    assert torch.allclose(aw, 2 / 50 * x.T @ err) and torch.allclose(ab, 2 / 50 * err.sum())


def test_numerical_gradient_of_a_sum_of_squares():
    t = torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.float64)
    g = ex.numerical_grad(lambda a: (a**2).sum(), t)
    assert g.shape == t.shape
    assert torch.allclose(g, 2 * t, atol=1e-6)


def test_numerical_gradient_does_not_change_its_input():
    t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    ex.numerical_grad(lambda a: (a**3).sum(), t)
    assert torch.equal(t, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))


def test_numerical_gradient_agrees_with_manual_gradient(data):
    x, y, w, b = data
    dw, _ = ex.manual_grads(x, y, w, b)
    nw = ex.numerical_grad(lambda v: loss_fn(x, y)(v, b), w)
    assert torch.allclose(dw, nw, atol=1e-6)


def test_fit_linear_recovers_the_true_line():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 3, generator=g)
    y = x @ torch.tensor([2.0, -3.0, 0.5]) + 1.0
    w, b = ex.fit_linear(x, y)
    assert torch.allclose(w, torch.tensor([2.0, -3.0, 0.5]), atol=1e-3), w
    assert abs(float(b) - 1.0) < 1e-3, b


def test_fit_linear_returns_plain_tensors():
    x = torch.randn(20, 2)
    w, b = ex.fit_linear(x, x.sum(1), steps=5)
    assert not w.requires_grad and not b.requires_grad, "return w.detach() and b.detach()"
