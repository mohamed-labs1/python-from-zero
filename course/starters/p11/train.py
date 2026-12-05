"""Train the Fashion-MNIST classifier and save the best weights to checkpoint.pt.

uv run python train.py                 # from projects/p11, on your GPU if you have one
uv run python train.py --epochs 3      # a quick run to check that everything works
"""

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from model import build_model, prepare
from pfz.data import load_fashion_mnist

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"training on {device}")

    images, labels = load_fashion_mnist("train")
    # 1. Shuffle, prepare() the images, and split off 5,000 for validation.
    # 2. Move the data and a build_model() to the device.
    # 3. Each epoch: train on shuffled, augmented batches, then measure validation accuracy.
    # 4. Whenever validation accuracy beats the best so far, save the weights:
    #        torch.save(model.state_dict(), HERE / "checkpoint.pt")
    raise NotImplementedError("write the training loop")


if __name__ == "__main__":
    main()
