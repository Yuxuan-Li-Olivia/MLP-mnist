from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    total_epochs: int
    train_loss: float
    test_loss: float
    test_acc: float  # in percent


_LINE_RE = re.compile(
    r"epoch (\d+)/(\d+): train_loss=([0-9.]+) test_loss=([0-9.]+) test_acc=([0-9.]+)%"
)


def parse_log(path: Path) -> list[EpochMetrics]:
    metrics: list[EpochMetrics] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _LINE_RE.search(line)
        if not m:
            continue
        metrics.append(
            EpochMetrics(
                epoch=int(m.group(1)),
                total_epochs=int(m.group(2)),
                train_loss=float(m.group(3)),
                test_loss=float(m.group(4)),
                test_acc=float(m.group(5)),
            )
        )
    return metrics


def plot_curves(
    *,
    title: str,
    series: dict[str, list[EpochMetrics]],
    out_path: Path,
    metric: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.5))

    for label, rows in series.items():
        if not rows:
            continue
        x = [r.epoch for r in rows]
        if metric == "test_acc":
            y = [r.test_acc for r in rows]
            plt.ylabel("Test Accuracy (%)")
        elif metric == "test_loss":
            y = [r.test_loss for r in rows]
            plt.ylabel("Test Loss")
        elif metric == "train_loss":
            y = [r.train_loss for r in rows]
            plt.ylabel("Train Loss")
        else:
            raise ValueError(f"unknown metric: {metric}")

        plt.plot(x, y, marker="o", linewidth=2, label=label)

    plt.title(title)
    plt.xlabel("Epoch")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot curves from hw4_mlp training logs")
    parser.add_argument("--outputs-dir", default="./outputs", help="Directory containing exp_*.log")
    parser.add_argument("--fig-dir", default="./report/figures", help="Output directory for figures")
    args = parser.parse_args(argv)

    outputs_dir = Path(args.outputs_dir)
    fig_dir = Path(args.fig_dir)

    def load(names: list[str]) -> dict[str, list[EpochMetrics]]:
        data: dict[str, list[EpochMetrics]] = {}
        for name in names:
            p = outputs_dir / f"{name}.log"
            data[name.replace("exp_", "")] = parse_log(p) if p.exists() else []
        return data

    # 1) Adam learning-rate sweep (same model)
    adam_lr = load([
        "exp_E_adam_128_lr0003",
        "exp_A_adam_128",
        "exp_F_adam_128_lr001",
    ])
    plot_curves(
        title="Adam learning-rate sweep (hidden_dims=(128,))",
        series=adam_lr,
        out_path=fig_dir / "adam_lr_sweep_test_acc.png",
        metric="test_acc",
    )

    # 2) SGD learning-rate sweep (same model)
    sgd_lr = load(
        [
            "exp_K_sgd_256_128_lr001",
            "exp_J_sgd_256_128_lr002",
            "exp_D_sgd_256_128_lr005",
            "exp_H_sgd_256_128_lr01",
        ]
    )
    plot_curves(
        title="SGD learning-rate sweep (hidden_dims=(256,128), momentum=0.9)",
        series=sgd_lr,
        out_path=fig_dir / "sgd_lr_sweep_test_acc.png",
        metric="test_acc",
    )

    # 3) Capacity / regularization comparison (Adam)
    capacity = load(
        [
            "exp_A_adam_128",
            "exp_B_adam_256_128",
            "exp_G_adam_512_256_128_do02",
        ]
    )
    plot_curves(
        title="Capacity/regularization comparison (Adam lr=1e-3)",
        series=capacity,
        out_path=fig_dir / "capacity_comparison_test_acc.png",
        metric="test_acc",
    )

    # 4) Longer training curve for the best config
    long_run = load(["exp_I_adam_512_256_128_do02_e10"])
    plot_curves(
        title="Longer training (512,256,128 + dropout=0.2, Adam lr=1e-3)",
        series=long_run,
        out_path=fig_dir / "long_run_test_acc.png",
        metric="test_acc",
    )

    # 5) 20-epoch recheck comparison
    recheck_20 = load(
        [
            "exp_L_adam_128_e20",
            "exp_M_sgd_256_128_lr005_e20",
            "exp_N_adam_512_256_128_do02_e20",
        ]
    )
    plot_curves(
        title="20-epoch recheck comparison",
        series=recheck_20,
        out_path=fig_dir / "recheck_20epoch_test_acc.png",
        metric="test_acc",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
