from __future__ import annotations

import torch

from twinvlm.assay.segmentation import dice_score, sensitivity


def test_dice_perfect() -> None:
    target = torch.randint(0, 4, (2, 8, 8, 8))
    assert dice_score(target.clone(), target, 4) == 1.0


def test_dice_disjoint() -> None:
    target = torch.ones(1, 4, 4, 4, dtype=torch.long)
    pred = torch.full((1, 4, 4, 4), 2, dtype=torch.long)
    assert dice_score(pred, target, 4) == 0.0


def test_sensitivity_recovers_positives() -> None:
    target = torch.zeros(1, 4, 4, 4, dtype=torch.long)
    target[..., 0] = 1
    pred = target.clone()
    assert sensitivity(pred, target, 4) == 1.0
    missed = torch.zeros_like(target)
    assert sensitivity(missed, target, 4) == 0.0
