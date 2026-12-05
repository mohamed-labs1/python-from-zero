import pytest
import torch
import torch.nn.functional as F
from torch import nn

from pfz.data import load_fashion_mnist
from pfz.testing import load

ex = load("m35.e2_cnn")


@pytest.fixture(scope="module")
def batch():
    images, labels = load_fashion_mnist("test")
    x = torch.from_numpy(images[:64]).float().div(255).unsqueeze(1)
    return x, torch.from_numpy(labels[:64]).long()


def test_the_network_returns_10_logits_per_image():
    out = ex.SmallCNN()(torch.rand(4, 1, 28, 28))
    assert out.shape == (4, 10)


def test_the_network_has_at_least_two_convolutions():
    convs = [m for m in ex.SmallCNN().modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) >= 2


def test_the_network_is_small():
    n = sum(p.numel() for p in ex.SmallCNN().parameters())
    assert n < 100_000, f"{n:,} parameters: keep it under 100,000"


def test_the_network_works_on_one_image_in_eval_mode():
    model = ex.SmallCNN().eval()
    with torch.no_grad():
        assert model(torch.rand(1, 1, 28, 28)).shape == (1, 10)


def test_it_can_memorize_one_batch(batch):
    torch.manual_seed(0)
    x, y = batch
    loss = ex.overfit_one_batch(ex.SmallCNN(), x, y)
    assert isinstance(loss, float)
    assert loss < 0.05, f"final loss {loss:.3f}: a healthy network gets close to 0 on one batch"


def candidates(image):
    """Every allowed result of augmenting one (1, 28, 28) image."""
    for flipped in (image, image.flip(-1)):
        padded = F.pad(flipped, (2, 2, 2, 2))
        for dy in range(5):
            for dx in range(5):
                yield padded[:, dy : dy + 28, dx : dx + 28]


def test_augment_keeps_the_shape_and_type(batch):
    x, _ = batch
    out = ex.augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and out.dtype == x.dtype


def test_augment_only_flips_and_shifts(batch):
    x, _ = batch
    out = ex.augment(x[:16], torch.Generator().manual_seed(1))
    for i in range(16):
        assert any(torch.equal(out[i], c) for c in candidates(x[i])), (
            f"image {i} isn't a mirrored and/or shifted copy with zeros filling the gap"
        )


def test_augment_makes_different_choices_for_each_image(batch):
    x, _ = batch
    out = ex.augment(x, torch.Generator().manual_seed(2))
    unchanged = sum(torch.equal(out[i], x[i]) for i in range(64))
    flipped = sum(
        any(torch.equal(out[i], c) for c in list(candidates(x[i]))[25:]) for i in range(64)
    )
    assert unchanged < 10, "most images should change"
    assert 15 < flipped < 49, f"{flipped} of 64 images were mirrored; expect about half"


def test_the_same_seed_gives_the_same_augmentation(batch):
    x, _ = batch
    a = ex.augment(x, torch.Generator().manual_seed(3))
    b = ex.augment(x, torch.Generator().manual_seed(3))
    c = ex.augment(x, torch.Generator().manual_seed(4))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_augment_does_not_change_its_input(batch):
    x, _ = batch
    before = x.clone()
    ex.augment(x, torch.Generator().manual_seed(5))
    assert torch.equal(x, before)
