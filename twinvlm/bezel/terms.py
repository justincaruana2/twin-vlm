from __future__ import annotations

import torch
from torch.nn import functional as F


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    cross = F.cross_entropy(logits, target)
    probs = F.softmax(logits, dim=1)
    classes = logits.shape[1]
    onehot = F.one_hot(target, num_classes=classes).movedim(-1, 1).to(probs.dtype)
    dims = tuple(range(2, probs.dim()))
    intersection = (probs * onehot).sum(dim=dims)
    cardinality = probs.sum(dim=dims) + onehot.sum(dim=dims)
    dice = (2.0 * intersection + 1.0) / (cardinality + 1.0)
    return (1.0 - dice.mean()) + cross


def classification_loss(
    logits: torch.Tensor, target: torch.Tensor, smoothing: float
) -> torch.Tensor:
    return F.cross_entropy(logits, target, label_smoothing=smoothing)


def smoothness_penalty(displacement: torch.Tensor) -> torch.Tensor:
    diff = displacement[:, :, 1:, :] - displacement[:, :, :-1, :]
    return diff.pow(2).sum(dim=-1).mean()
