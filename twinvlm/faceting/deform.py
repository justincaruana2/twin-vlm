from __future__ import annotations

import torch
from torch import nn


class DeformationField(nn.Module):
    def __init__(self, dim: int, hidden: int, points: int) -> None:
        super().__init__()
        self.points = points
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, points * 3),
        )

    def forward(self, vertebra_features: torch.Tensor) -> torch.Tensor:
        batch, groups, _ = vertebra_features.shape
        flat = self.net(vertebra_features)
        return flat.reshape(batch, groups, self.points, 3)
