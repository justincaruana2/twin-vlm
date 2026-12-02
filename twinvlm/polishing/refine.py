from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class TextGuidedRefinement(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.value = nn.Linear(dim, dim)
        self.scale = 1.0 / math.sqrt(dim)

    def forward(self, tokens: torch.Tensor, text_set: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(tokens, text_set.transpose(1, 2)) * self.scale
        weights = F.softmax(scores, dim=-1)
        refined = torch.matmul(weights, self.value(text_set))
        return tokens + refined
