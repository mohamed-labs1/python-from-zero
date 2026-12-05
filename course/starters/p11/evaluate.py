"""Measure the trained model on the 10,000 test images, and draw its mistakes.

    uv run python evaluate.py        # from projects/p11, after training

Writes confusion.png and mistakes.png next to this file.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, not to a window
import matplotlib.pyplot as plt
import torch

from model import CLASSES, build_model, prepare
from pfz.data import load_fashion_mnist

HERE = Path(__file__).parent


def main() -> None:
    images, labels = load_fashion_mnist("test")
    model = build_model()
    model.load_state_dict(torch.load(HERE / "checkpoint.pt", map_location="cpu", weights_only=True))
    model.eval()
    x, y = prepare(torch.from_numpy(images)), torch.from_numpy(labels).long()
    with torch.no_grad():
        predicted = torch.cat([model(x[i : i + 1000]).argmax(1) for i in range(0, len(x), 1000)])

    print(f"test accuracy: {(predicted == y).float().mean().item():.2%}\n")
    confusion = torch.zeros(10, 10, dtype=torch.long)
    for t, p in zip(y.tolist(), predicted.tolist()):
        confusion[t, p] += 1
    print("accuracy of each class:")
    for i, name in enumerate(CLASSES):
        print(f"  {name:12} {confusion[i, i].item() / confusion[i].sum().item():.1%}")

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(10):
        for j in range(10):
            value = confusion[i, j].item()
            ax.text(
                j,
                i,
                value,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > confusion.max().item() / 2 else "black",
            )
    fig.tight_layout()
    fig.savefig(HERE / "confusion.png", dpi=120)

    wrong = (predicted != y).nonzero().flatten()[:24].tolist()
    fig, axes = plt.subplots(4, 6, figsize=(10, 7.5))
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"true: {CLASSES[y[i]]}\nguess: {CLASSES[predicted[i]]}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "mistakes.png", dpi=120)
    print("\nwrote confusion.png and mistakes.png")


if __name__ == "__main__":
    main()
