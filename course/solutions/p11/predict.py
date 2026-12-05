"""Classify clothes with the trained model."""

from functools import cache
from pathlib import Path

import numpy as np
import torch
from model import CLASSES, build_model, prepare

CHECKPOINT = Path(__file__).parent / "checkpoint.pt"


@cache
def _model() -> torch.nn.Module:
    """Load the weights once; later calls reuse the same model."""
    model = build_model()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    return model.eval()


def predict(images: np.ndarray | torch.Tensor) -> list[str]:
    """uint8 images of shape (N, 28, 28) -> a list of N class names."""
    x = torch.as_tensor(np.asarray(images, dtype=np.uint8))
    with torch.no_grad():
        best = _model()(prepare(x)).argmax(dim=1)
    return [CLASSES[i] for i in best.tolist()]
