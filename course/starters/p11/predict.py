"""Classify clothes with the trained model."""

from functools import cache
from pathlib import Path

import numpy as np
import torch

from model import CLASSES, build_model, prepare

CHECKPOINT = Path(__file__).parent / "checkpoint.pt"


def predict(images: np.ndarray | torch.Tensor) -> list[str]:
    """uint8 images of shape (N, 28, 28) -> a list of N class names."""
    raise NotImplementedError("write predict")
