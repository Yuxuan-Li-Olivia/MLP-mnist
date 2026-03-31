from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import torch
from torch import nn

from hw4_mlp.data import DataConfig, make_mnist_loaders
from hw4_mlp.model import MLP, MLPConfig, parse_hidden_dims


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 5
    lr: float = 1e-3
    optimizer: str = "adam"  # adam | sgd
    seed: int = 42
    device: str = "auto"  # auto | cpu | cuda
    log_every: int = 100
    save_path: str | None = None


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _get_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    *,
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_every: int,
) -> float:
    model.train()

    total_loss = 0.0
    seen = 0

    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        x = images.view(images.size(0), -1)

        logits = model(x)
        loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch = images.size(0)
        total_loss += float(loss.item()) * batch
        seen += batch

        if log_every > 0 and step % log_every == 0:
            avg = total_loss / max(seen, 1)
            print(f"epoch {epoch} step {step}: loss={avg:.4f}")

    return total_loss / max(seen, 1)


@torch.no_grad()
def evaluate(
    *,
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        x = images.view(images.size(0), -1)
        logits = model(x)

        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * images.size(0)

        preds = torch.argmax(logits, dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MLP on MNIST (HW4)")

    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--hidden-dims", nargs="*", default=["128"], help="e.g. --hidden-dims 256 128")
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--log-every", type=int, default=100)

    parser.add_argument("--save-path", default=None, help="Optional: path to save model .pt")

    args = parser.parse_args(argv)

    _set_seed(args.seed)
    device = _get_device(args.device)

    data_cfg = DataConfig(data_dir=args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers)
    train_loader, test_loader = make_mnist_loaders(data_cfg)

    hidden_dims = parse_hidden_dims(args.hidden_dims)
    model_cfg = MLPConfig(hidden_dims=hidden_dims, dropout=float(args.dropout))
    model = MLP(model_cfg).to(device)

    criterion = nn.CrossEntropyLoss()

    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    print(f"device={device}")
    print(f"hidden_dims={hidden_dims} dropout={args.dropout}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            log_every=args.log_every,
        )
        test_loss, test_acc = evaluate(model=model, loader=test_loader, device=device)
        print(
            f"epoch {epoch}/{args.epochs}: train_loss={train_loss:.4f} test_loss={test_loss:.4f} test_acc={test_acc*100:.2f}%"
        )

    if args.save_path:
        os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
        torch.save({"model_cfg": model_cfg, "state_dict": model.state_dict()}, args.save_path)
        print(f"saved: {args.save_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
