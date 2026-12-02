from __future__ import annotations

import torch

from twinvlm.crown.contrastive import info_nce


def test_aligned_beats_shuffled() -> None:
    torch.manual_seed(0)
    image = torch.randn(8, 16)
    text = image.clone()
    aligned = info_nce(image, text, 0.07)
    shuffled = info_nce(image, text[torch.randperm(8)], 0.07)
    assert aligned < shuffled


def test_perfect_alignment_near_zero() -> None:
    image = torch.eye(6)
    loss = info_nce(image, image.clone(), 0.05)
    assert float(loss) < 0.1


def test_temperature_changes_loss() -> None:
    torch.manual_seed(1)
    image = torch.randn(8, 16)
    text = torch.randn(8, 16)
    cold = info_nce(image, text, 0.01)
    warm = info_nce(image, text, 1.0)
    assert abs(float(cold) - float(warm)) > 1e-4
