"""Exercise m34-e1: Gradients by hand and by autograd

In Module 27 you derived backpropagation and built a miniature autograd, your `Var` class.
PyTorch's **autograd** is the full-strength version, for whole tensors. Here you compute
gradients both by hand and with autograd, for linear regression, and check that they agree.

The model predicts `pred = x @ w + b` for inputs `x` of shape (N, D), weights `w` of shape (D,)
and a bias `b` (a tensor holding one number), and the loss is the mean squared error
`((pred - y) ** 2).mean()`.

1. `manual_grads(x, y, w, b)` returns `(dw, db)`, the gradients of the loss with respect to `w`
   and `b`, using only tensor arithmetic: no autograd. With `err = pred - y`, calculus gives
   `dw = 2 / N * x.T @ err` and `db = 2 / N * err.sum()`.
2. `autograd_grads(x, y, w, b)` returns the same gradients using autograd. Make copies of `w`
   and `b` that track gradients (`w.detach().clone().requires_grad_(True)`), compute the loss
   from them, call `loss.backward()`, and return the copies' `.grad`. Leave `w` and `b` alone.
3. `numerical_grad(f, t, eps=1e-3)` estimates the gradient of `f`, a function that takes a
   tensor and returns a one-number tensor, at the point `t`, one element at a time, with
   *central differences*: `(f(t + eps * e) - f(t - eps * e)) / (2 * eps)`, where `e` is 1 at
   that element and 0 everywhere else. Return a tensor shaped like `t`. This is how you test
   gradient code when you aren't sure it's right: it's slow, but it can't be wrong in the
   same way.
4. `fit_linear(x, y, lr=0.1, steps=500)` learns `w` and `b` by gradient descent with autograd.
   Start both at zero, with `requires_grad=True`. Each step: compute the loss, call
   `loss.backward()`, then, inside `with torch.no_grad():`, move each parameter against its
   gradient (`w -= lr * w.grad`) and clear the gradient (`w.grad = None`). Return `(w, b)`
   detached from autograd (`w.detach()`).

Check your work:  uv run pfz check m34-e1
"""

import torch


def manual_grads(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
    raise NotImplementedError("write manual_grads")


def autograd_grads(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
    raise NotImplementedError("write autograd_grads")


def numerical_grad(f, t: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    raise NotImplementedError("write numerical_grad")


def fit_linear(x: torch.Tensor, y: torch.Tensor, lr: float = 0.1, steps: int = 500):
    raise NotImplementedError("write fit_linear")


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(200, 3)
    y = x @ torch.tensor([2.0, -3.0, 0.5]) + 1.0
    w, b = fit_linear(x, y)
    print("learned w =", w, "b =", b)
