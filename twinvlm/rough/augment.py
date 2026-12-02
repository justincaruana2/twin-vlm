from __future__ import annotations

import torch

from twinvlm.parcel.schema import AugmentSpec


def _uniform(generator: torch.Generator, low: float, high: float) -> float:
    span = high - low
    return low + span * float(torch.rand(1, generator=generator).item())


def apply_augment(
    volume: torch.Tensor,
    seg: torch.Tensor,
    spec: AugmentSpec,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not spec.enabled:
        return volume, seg

    vol = volume
    mask = seg

    for axis in (1, 2):
        if torch.rand(1, generator=generator).item() < 0.5:
            vol = torch.flip(vol, dims=[axis])
            mask = torch.flip(mask, dims=[axis - 1])

    shift = int(round(_uniform(generator, -spec.translation_mm, spec.translation_mm) * 0.1))
    if shift != 0:
        vol = torch.roll(vol, shifts=shift, dims=3)
        mask = torch.roll(mask, shifts=shift, dims=2)

    gamma = _uniform(generator, spec.gamma_min, spec.gamma_max)
    scaled = (vol.clamp(-1.0, 1.0) + 1.0) * 0.5
    scaled = scaled.clamp(min=1e-6).pow(gamma)
    vol = scaled * 2.0 - 1.0

    noise = torch.randn(vol.shape, generator=generator) * spec.noise_sigma
    vol = (vol + noise).clamp(-1.0, 1.0)

    return vol, mask
