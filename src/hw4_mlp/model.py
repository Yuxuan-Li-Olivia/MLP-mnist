from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class MLPConfig:
    input_dim: int = 28 * 28
    hidden_dims: Sequence[int] = (128,)
    num_classes: int = 10
    dropout: float = 0.0


class MLP(nn.Module):
    def __init__(self, cfg: MLPConfig):
        super().__init__()

        layers: list[nn.Module] = []
        in_dim = cfg.input_dim

        for hidden_dim in cfg.hidden_dims:
            layers.append(nn.Linear(in_dim, int(hidden_dim)))
            layers.append(nn.ReLU())
            if cfg.dropout and cfg.dropout > 0:
                layers.append(nn.Dropout(p=float(cfg.dropout)))
            in_dim = int(hidden_dim)

        layers.append(nn.Linear(in_dim, cfg.num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_hidden_dims(values: Iterable[str]) -> tuple[int, ...]:
    dims: list[int] = []
    for v in values:
        v = v.strip()
        if not v:
            continue
        dims.append(int(v))
    if not dims:
        return (128,)
    return tuple(dims)
