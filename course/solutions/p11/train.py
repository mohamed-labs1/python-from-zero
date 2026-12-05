"""Train the Fashion-MNIST classifier and save the best weights to checkpoint.pt.

uv run python train.py                 # from projects/p11, on your GPU if you have one
uv run python train.py --epochs 3      # a quick run to check that everything works
"""

import argparse
import json
import time
from pathlib import Path

import torch
from model import build_model, prepare
from torch import nn

from pfz.data import load_fashion_mnist

HERE = Path(__file__).parent


def augment(x: torch.Tensor, max_shift: int = 2) -> torch.Tensor:
    """Mirror half the images and shift each by up to 2 pixels, all on the GPU."""
    n, _, h, w = x.shape
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(-1), x)
    background = x.amin()  # what a zero pixel becomes after normalizing
    padded = nn.functional.pad(x, (max_shift,) * 4, value=float(background))
    dy = torch.randint(0, 2 * max_shift + 1, (n,), device=x.device)
    dx = torch.randint(0, 2 * max_shift + 1, (n,), device=x.device)
    rows = (dy.view(n, 1) + torch.arange(h, device=x.device)).view(n, 1, h, 1)
    cols = (dx.view(n, 1) + torch.arange(w, device=x.device)).view(n, 1, 1, w)
    batch = torch.arange(n, device=x.device).view(n, 1, 1, 1)
    channel = torch.arange(x.shape[1], device=x.device).view(1, -1, 1, 1)
    return padded[batch, channel, rows, cols]


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1000) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            correct += (
                (model(x[i : i + batch_size]).argmax(1) == y[i : i + batch_size]).sum().item()
            )
    return correct / len(x)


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

    # The whole dataset fits in GPU memory (60,000 x 28 x 28 floats is 188 MB), so it goes there
    # once and batches are sliced from it, with no copying during training.
    images, labels = load_fashion_mnist("train")
    order = torch.randperm(len(images))
    x_all, y_all = prepare(torch.from_numpy(images))[order], torch.from_numpy(labels).long()[order]
    x_train, y_train = x_all[5000:].to(device), y_all[5000:].to(device)
    x_val, y_val = x_all[:5000].to(device), y_all[:5000].to(device)

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    steps_per_epoch = len(x_train) // args.batch_size
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    history, best = [], 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.perf_counter(), 0.0
        perm = torch.randperm(len(x_train), device=device)
        for step in range(steps_per_epoch):
            idx = perm[step * args.batch_size : (step + 1) * args.batch_size]
            xb, yb = augment(x_train[idx]), y_train[idx]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = loss_fn(model(xb), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        val_acc = evaluate(model, x_val, y_val)
        history.append({"epoch": epoch, "loss": total / steps_per_epoch, "val_accuracy": val_acc})
        print(
            f"epoch {epoch:2d}  loss {total / steps_per_epoch:.4f}  val accuracy {val_acc:.4f}  "
            f"({time.perf_counter() - start:.1f} s)"
        )
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), HERE / "checkpoint.pt")
    (HERE / "history.json").write_text(json.dumps(history, indent=2))
    print(f"best validation accuracy {best:.4f}; weights saved to checkpoint.pt")


if __name__ == "__main__":
    main()
