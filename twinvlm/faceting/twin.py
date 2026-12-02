from __future__ import annotations

import math

import torch


def canonical_template(points: int) -> torch.Tensor:
    indices = torch.arange(points, dtype=torch.float32)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    z = 1.0 - 2.0 * (indices + 0.5) / points
    radius = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    theta = golden * indices
    x = radius * torch.cos(theta)
    y = radius * torch.sin(theta)
    return torch.stack([x, y, z], dim=-1)


def assemble_twin(template: torch.Tensor, displacement: torch.Tensor) -> torch.Tensor:
    return template.view(1, 1, -1, 3) + displacement


def generate_twins(template: torch.Tensor, displacement: torch.Tensor) -> torch.Tensor:
    return assemble_twin(template, displacement)
