import pytest
import torch
from torch import nn

from pfz.data import digits_split
from pfz.testing import load

ex = load("m34.e2_digits")


@pytest.fixture(scope="module")
def digits():
    return tuple(torch.from_numpy(a) for a in digits_split())


@pytest.fixture(scope="module")
def trained(digits):
    X_train, _, y_train, _ = digits
    model = ex.make_model()
    losses = ex.train(model, X_train, y_train)
    return model, losses


def test_the_model_maps_64_pixels_to_10_logits():
    model = ex.make_model()
    assert isinstance(model, nn.Module)
    assert model(torch.rand(5, 64)).shape == (5, 10)


@pytest.mark.parametrize("hidden,count", [(64, 4810), (32, 2410)])
def test_the_model_has_one_hidden_layer(hidden, count):
    n = sum(p.numel() for p in ex.make_model(hidden).parameters())
    assert n == count, f"expected {count} parameters: 64x{hidden}+{hidden} then {hidden}x10+10"


def test_the_model_outputs_logits_not_probabilities():
    out = ex.make_model()(torch.rand(8, 64))
    assert not torch.allclose(out.sum(dim=1), torch.ones(8)), "leave out the softmax"


def test_train_returns_one_loss_per_epoch(digits):
    X_train, _, y_train, _ = digits
    losses = ex.train(ex.make_model(), X_train[:256], y_train[:256], epochs=3)
    assert isinstance(losses, list) and len(losses) == 3
    assert all(isinstance(v, float) for v in losses)


def test_training_reduces_the_loss(trained):
    _, losses = trained
    assert losses[-1] < losses[0] * 0.3, f"loss went from {losses[0]:.3f} to {losses[-1]:.3f}"


def test_the_trained_network_recognises_new_digits(digits, trained):
    _, X_test, _, y_test = digits
    model, _ = trained
    acc = ex.accuracy(model, X_test, y_test)
    assert isinstance(acc, float)
    assert acc >= 0.95, f"test accuracy {acc:.3f}, expected at least 0.95"


def same_start(extra_random_numbers):
    """The same starting weights, but the random number generator left in a different state."""
    torch.manual_seed(123)
    model = ex.make_model()
    torch.rand(extra_random_numbers)
    return model


def test_the_same_seed_gives_the_same_run(digits):
    X_train, _, y_train, _ = digits
    a = ex.train(same_start(5), X_train[:300], y_train[:300], epochs=2, seed=7)
    b = ex.train(same_start(17), X_train[:300], y_train[:300], epochs=2, seed=7)
    assert a == b, "call torch.manual_seed(seed) at the start of train"


def test_a_different_seed_gives_a_different_run(digits):
    X_train, _, y_train, _ = digits
    a = ex.train(same_start(5), X_train[:300], y_train[:300], epochs=2, seed=1)
    b = ex.train(same_start(5), X_train[:300], y_train[:300], epochs=2, seed=2)
    assert a != b


def test_accuracy_of_a_perfect_and_a_useless_model():
    X = torch.eye(64)[:10]
    y = torch.arange(10)
    model = nn.Linear(64, 10, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(10, 64))
    assert ex.accuracy(model, X, y) == 1.0
    assert ex.accuracy(model, X, (y + 1) % 10) == 0.0


def test_predict_proba_gives_probabilities(trained, digits):
    model, _ = trained
    p = ex.predict_proba(model, digits[1][:20])
    assert p.shape == (20, 10)
    assert torch.allclose(p.sum(dim=1), torch.ones(20), atol=1e-5)
    assert (p >= 0).all()
