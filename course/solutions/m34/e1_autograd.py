"""Reference solution for m34-e1: Gradients by hand and by autograd."""

import torch


def _loss(x, y, w, b):
    return ((x @ w + b - y) ** 2).mean()


def manual_grads(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
    err = x @ w + b - y
    n = x.shape[0]
    return 2 / n * x.T @ err, 2 / n * err.sum()


def autograd_grads(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
    w = w.detach().clone().requires_grad_(True)
    b = b.detach().clone().requires_grad_(True)
    _loss(x, y, w, b).backward()
    return w.grad, b.grad


def numerical_grad(f, t: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    grad = torch.zeros_like(t)
    flat = grad.view(-1)
    for i in range(t.numel()):
        e = torch.zeros_like(t).view(-1)
        e[i] = eps
        e = e.view_as(t)
        flat[i] = (f(t + e) - f(t - e)) / (2 * eps)
    return grad


def fit_linear(x: torch.Tensor, y: torch.Tensor, lr: float = 0.1, steps: int = 500):
    w = torch.zeros(x.shape[1], dtype=x.dtype, requires_grad=True)
    b = torch.zeros((), dtype=x.dtype, requires_grad=True)
    for _ in range(steps):
        loss = _loss(x, y, w, b)
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad = None
        b.grad = None
    return w.detach(), b.detach()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(200, 3)
    y = x @ torch.tensor([2.0, -3.0, 0.5]) + 1.0
    w, b = fit_linear(x, y)
    print("learned w =", w, "b =", b)
