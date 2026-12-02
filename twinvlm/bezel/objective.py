from __future__ import annotations

from typing import TypedDict

import torch

from twinvlm.parcel.schema import LossSpec


class LossParts(TypedDict):
    segmentation: torch.Tensor
    cse: torch.Tensor
    classification: torch.Tensor
    smoothness: torch.Tensor


def total_objective(parts: LossParts, loss: LossSpec) -> torch.Tensor:
    return (
        parts["segmentation"]
        + loss.alpha * parts["cse"]
        + loss.beta * parts["classification"]
        + loss.gamma * parts["smoothness"]
    )
