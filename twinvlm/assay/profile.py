from __future__ import annotations

import time
from typing import TypedDict

import torch

from twinvlm.gauge import count_parameters
from twinvlm.rough.loaders import Batch
from twinvlm.solitaire import TwinVLM


class ProfileReport(TypedDict):
    parameters_millions: float
    latency_seconds: float
    peak_memory_gib: float


def profile_forward(
    model: TwinVLM, batch: Batch, device: torch.device, repeats: int = 3
) -> ProfileReport:
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        model(batch)
        start = time.perf_counter()
        for _ in range(repeats):
            model(batch)
        elapsed = (time.perf_counter() - start) / repeats
    if device.type == "cuda":
        peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
    else:
        peak = 0.0
    return ProfileReport(
        parameters_millions=count_parameters(model) / 1.0e6,
        latency_seconds=elapsed,
        peak_memory_gib=peak,
    )
