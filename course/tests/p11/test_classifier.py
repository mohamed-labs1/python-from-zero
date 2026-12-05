import re

import numpy as np
import pytest
import torch

from pfz.data import load_fashion_mnist
from pfz.testing import load_project, project_dir

model_mod = load_project("p11", "model")
HERE = project_dir("p11")
CHECKPOINT = HERE / "checkpoint.pt"


@pytest.fixture(scope="module")
def test_set():
    images, labels = load_fashion_mnist("test")
    return images, labels


@pytest.fixture(scope="module")
def trained():
    assert CHECKPOINT.exists(), "train your model first: uv run python train.py (in projects/p11)"
    model = model_mod.build_model()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    return model.eval()


def test_the_model_maps_images_to_10_logits():
    x = model_mod.prepare(torch.randint(0, 256, (3, 28, 28), dtype=torch.uint8))
    assert model_mod.build_model()(x).shape == (3, 10)


def test_the_model_has_at_most_a_million_parameters():
    n = sum(p.numel() for p in model_mod.build_model().parameters())
    assert n <= 1_000_000, f"{n:,} parameters"


def test_mean_and_std_come_from_the_training_images():
    assert abs(model_mod.MEAN - 0.286) < 0.005, (
        "MEAN should be the mean training pixel, scaled to 0..1"
    )
    assert abs(model_mod.STD - 0.353) < 0.005, (
        "STD should be the training pixels' standard deviation"
    )


def test_prepare_scales_and_normalizes():
    images = torch.tensor([[[0, 255] * 14] * 28], dtype=torch.uint8)
    x = model_mod.prepare(images)
    assert x.shape == (1, 1, 28, 28) and x.dtype == torch.float32
    low, high = -model_mod.MEAN / model_mod.STD, (1 - model_mod.MEAN) / model_mod.STD
    assert torch.allclose(x[0, 0, 0, :2], torch.tensor([low, high]), atol=1e-5)


def test_the_checkpoint_is_saved_and_small():
    assert CHECKPOINT.exists(), "train your model first: uv run python train.py (in projects/p11)"
    assert CHECKPOINT.stat().st_size < 10_000_000, "keep checkpoint.pt under 10 MB"


def test_the_checkpoint_fits_the_model(trained):
    assert trained is not None


def test_test_accuracy_is_at_least_91_percent(trained, test_set):
    images, labels = test_set
    x, y = model_mod.prepare(torch.from_numpy(images)), torch.from_numpy(labels).long()
    with torch.no_grad():
        predicted = torch.cat([trained(x[i : i + 1000]).argmax(1) for i in range(0, len(x), 1000)])
    acc = (predicted == y).float().mean().item()
    assert acc >= 0.91, f"test accuracy {acc:.2%}, needs at least 91%"


def test_predict_returns_class_names(trained, test_set):
    predict = load_project("p11", "predict").predict
    images, _ = test_set
    names = predict(images[:20])
    assert isinstance(names, list) and len(names) == 20
    with torch.no_grad():
        expected = trained(model_mod.prepare(torch.from_numpy(images[:20]))).argmax(1).tolist()
    assert names == [model_mod.CLASSES[i] for i in expected]


def test_predict_accepts_a_tensor(trained, test_set):
    predict = load_project("p11", "predict").predict
    images, _ = test_set
    assert predict(torch.from_numpy(images[:3])) == predict(np.array(images[:3]))


def test_the_training_script_saves_the_checkpoint():
    text = (HERE / "train.py").read_text(encoding="utf-8")
    assert "checkpoint.pt" in text and "__main__" in text
    assert "NotImplementedError" not in text, "finish train.py"


def test_the_report_has_the_three_sections():
    text = (HERE / "REPORT.md").read_text(encoding="utf-8")
    for heading in ["## Results", "## Mistakes", "## Model card"]:
        assert re.search(rf"^{heading}", text, re.M), f"REPORT.md needs a section '{heading}'"
    results = text.split("## Results", 1)[1].split("##", 1)[0]
    assert re.search(r"\d+(\.\d+)?\s*%", results), (
        "give your test accuracy as a percentage in Results"
    )
    starter_prompt = "Your test accuracy (as a percentage)"
    assert starter_prompt not in text, "replace the template's prompts with your own report"
