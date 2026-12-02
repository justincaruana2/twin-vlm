from __future__ import annotations

import torch
from torch import nn

from twinvlm.parcel.schema import ModelSpec
from twinvlm.sawing.embedding import VolumetricPatchEmbed
from twinvlm.sawing.transformer import EncoderBlock


def grid_size(input_size: int, patch: int) -> int:
    if input_size % patch != 0:
        raise ValueError(f"input size {input_size} must be divisible by patch {patch}")
    return input_size // patch


class VolumeEncoder(nn.Module):
    def __init__(self, model: ModelSpec, input_size: int) -> None:
        super().__init__()
        side = grid_size(input_size, model.patch_size)
        self.grid = side
        num_patches = side**3
        self.embed = VolumetricPatchEmbed(
            1, model.dim, model.patch_size, num_patches, model.dropout
        )
        self.blocks = nn.ModuleList(
            EncoderBlock(model.dim, model.heads, model.mlp_ratio, model.dropout)
            for _ in range(model.depth)
        )
        self.norm = nn.LayerNorm(model.dim)

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(volume)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


class DualStreamEncoder(nn.Module):
    def __init__(self, model: ModelSpec, input_size: int) -> None:
        super().__init__()
        self.ct_stream = VolumeEncoder(model, input_size)
        self.mri_stream = VolumeEncoder(model, input_size)
        self.grid = self.ct_stream.grid

    def forward(self, volume: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        ct_tokens = self.ct_stream(volume)
        is_mri = (modality == 1).view(-1, 1, 1).to(ct_tokens.dtype)
        if torch.any(modality == 1):
            mri_tokens = self.mri_stream(volume)
            return is_mri * mri_tokens + (1.0 - is_mri) * ct_tokens
        return ct_tokens
