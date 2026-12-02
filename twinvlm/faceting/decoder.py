from __future__ import annotations

import math

import torch
from torch import nn


def _upsample_stages(patch: int) -> int:
    stages = int(round(math.log2(patch)))
    if 2**stages != patch:
        raise ValueError(f"patch size {patch} must be a power of two")
    return stages


class SegmentationDecoder(nn.Module):
    def __init__(self, dim: int, patch: int, seg_classes: int, grid: int) -> None:
        super().__init__()
        self.grid = grid
        self.dim = dim
        stages = _upsample_stages(patch)
        channels = dim
        blocks: list[nn.Module] = []
        for _ in range(stages):
            nxt = max(seg_classes * 2, channels // 2)
            blocks.append(nn.ConvTranspose3d(channels, nxt, kernel_size=2, stride=2))
            blocks.append(nn.GroupNorm(1, nxt))
            blocks.append(nn.GELU())
            blocks.append(nn.Conv3d(nxt, nxt, kernel_size=3, padding=1))
            blocks.append(nn.GELU())
            channels = nxt
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv3d(channels, seg_classes, kernel_size=1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch = tokens.shape[0]
        volume = tokens.transpose(1, 2).reshape(batch, self.dim, self.grid, self.grid, self.grid)
        decoded = self.body(volume)
        return self.head(decoded)
