from __future__ import annotations

import torch
from torch import nn


class VolumetricPatchEmbed(nn.Module):
    def __init__(
        self, in_channels: int, dim: int, patch: int, num_patches: int, dropout: float
    ) -> None:
        super().__init__()
        self.proj = nn.Conv3d(in_channels, dim, kernel_size=patch, stride=patch)
        self.position = nn.Parameter(torch.zeros(1, num_patches, dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        projected = self.proj(volume)
        flattened = projected.flatten(2).transpose(1, 2)
        return self.dropout(flattened + self.position)
