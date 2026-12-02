from __future__ import annotations

import torch
from torch import nn

from twinvlm.parcel.schema import ModelSpec


class GradingHead(nn.Module):
    def __init__(self, model: ModelSpec) -> None:
        super().__init__()
        hidden = model.dim
        self.trunk = nn.Sequential(nn.Linear(model.dim, hidden), nn.GELU())
        self.detect = nn.Linear(hidden, model.num_classes)
        self.pfirmann = nn.Linear(hidden, model.pfirmann_classes)
        self.modic = nn.Linear(hidden, model.modic_classes)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = tokens.mean(dim=1)
        features = self.trunk(pooled)
        return {
            "detect": self.detect(features),
            "pfirmann": self.pfirmann(features),
            "modic": self.modic(features),
        }
