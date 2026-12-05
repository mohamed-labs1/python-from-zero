"""Reference solution for m34-e2: The digits network, in PyTorch."""

import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pfz.data import digits_split


def make_model(hidden: int = 64) -> nn.Module:
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def train(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 0,
    device: str = "cpu",
) -> list[float]:
    torch.manual_seed(seed)
    model.to(device)
    model.train()
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    for _ in range(epochs):
        total, count = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
            count += len(xb)
        losses.append(total / count)
    return losses


def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor, device: str = "cpu") -> float:
    model.eval()
    with torch.no_grad():
        predictions = model(X.to(device)).argmax(dim=1)
    return (predictions == y.to(device)).float().mean().item()


def predict_proba(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        return torch.softmax(model(X.to(device)), dim=1).cpu()


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = (torch.from_numpy(a) for a in digits_split())
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        model = make_model()
        start = time.perf_counter()
        losses = train(model, X_train, y_train, device=device)
        print(
            f"{device}: {time.perf_counter() - start:.1f} s, final loss {losses[-1]:.3f}, "
            f"test accuracy {accuracy(model, X_test, y_test, device=device):.3f}"
        )
