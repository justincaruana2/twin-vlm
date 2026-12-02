from __future__ import annotations

import math

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from twinvlm.parcel.schema import OptimSpec


def build_optimizer(model: torch.nn.Module, spec: OptimSpec) -> AdamW:
    return AdamW(
        model.parameters(),
        lr=spec.lr,
        betas=(spec.beta1, spec.beta2),
        eps=spec.eps,
        weight_decay=spec.weight_decay,
    )


def build_scheduler(
    optimizer: AdamW,
    spec: OptimSpec,
    warmup_steps: int,
    total_steps: int,
) -> LambdaLR:
    start_factor = spec.warmup_start_lr / spec.lr
    floor = max(total_steps, warmup_steps + 1)

    def factor(step: int) -> float:
        if step < warmup_steps:
            progress = step / max(warmup_steps, 1)
            return start_factor + (1.0 - start_factor) * progress
        cosine_progress = (step - warmup_steps) / max(floor - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(cosine_progress, 1.0)))

    return LambdaLR(optimizer, lr_lambda=factor)
