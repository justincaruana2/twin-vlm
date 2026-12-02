from __future__ import annotations

import torch


def volume_change(template: torch.Tensor, displacement: torch.Tensor) -> torch.Tensor:
    deformed = template.view(1, 1, -1, 3) + displacement
    base_radius = template.norm(dim=-1).mean().clamp(min=1e-6)
    deformed_radius = deformed.norm(dim=-1).mean(dim=-1)
    ratio = (deformed_radius / base_radius).pow(3) - 1.0
    return ratio.mean(dim=-1)


def shape_irregularity(displacement: torch.Tensor) -> torch.Tensor:
    centre = displacement.mean(dim=2, keepdim=True)
    deviation = (displacement - centre).pow(2).sum(dim=-1)
    per_group = deviation.mean(dim=2).clamp(min=0.0).sqrt()
    return per_group.mean(dim=-1)
