from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from twinvlm.rough.loaders import Batch, Sample, move_batch
from twinvlm.solitaire import TwinVLM


def dice_score(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    scores: list[float] = []
    for cls in range(1, num_classes):
        p = pred == cls
        t = target == cls
        denom = float(p.sum().item() + t.sum().item())
        if denom == 0.0:
            continue
        inter = float((p & t).sum().item())
        scores.append(2.0 * inter / denom)
    if not scores:
        return 1.0
    return sum(scores) / len(scores)


def sensitivity(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    scores: list[float] = []
    for cls in range(1, num_classes):
        t = target == cls
        positives = float(t.sum().item())
        if positives == 0.0:
            continue
        true_positive = float(((pred == cls) & t).sum().item())
        scores.append(true_positive / positives)
    if not scores:
        return 1.0
    return sum(scores) / len(scores)


def evaluate_segmentation(
    model: TwinVLM,
    loader: DataLoader[Sample],
    device: torch.device,
    num_classes: int,
) -> dict[str, float]:
    model.eval()
    dice_total = 0.0
    sens_total = 0.0
    count = 0
    with torch.no_grad():
        for raw in loader:
            batch: Batch = move_batch(raw, device)
            output = model(batch)
            pred = output["seg_logits"].argmax(dim=1)
            dice_total += dice_score(pred, batch["seg"], num_classes)
            sens_total += sensitivity(pred, batch["seg"], num_classes)
            count += 1
    denom = max(count, 1)
    return {"dice": dice_total / denom, "sensitivity": sens_total / denom}
