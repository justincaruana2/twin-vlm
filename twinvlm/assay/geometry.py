from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage


def _surface_distances(
    pred: np.ndarray, target: np.ndarray, spacing: float
) -> tuple[np.ndarray, np.ndarray]:
    pred_surface = pred ^ ndimage.binary_erosion(pred)
    target_surface = target ^ ndimage.binary_erosion(target)
    if not pred_surface.any() or not target_surface.any():
        zero = np.zeros(1, dtype=np.float64)
        return zero, zero
    dt_target = ndimage.distance_transform_edt(~target_surface) * spacing
    dt_pred = ndimage.distance_transform_edt(~pred_surface) * spacing
    return dt_target[pred_surface], dt_pred[target_surface]


def hd95(pred: np.ndarray, target: np.ndarray, spacing: float = 1.0) -> float:
    a, b = _surface_distances(pred.astype(bool), target.astype(bool), spacing)
    both = np.concatenate([a, b])
    return float(np.percentile(both, 95))


def assd(pred: np.ndarray, target: np.ndarray, spacing: float = 1.0) -> float:
    a, b = _surface_distances(pred.astype(bool), target.astype(bool), spacing)
    return float((a.mean() + b.mean()) / 2.0)


def surface_dice(
    pred: np.ndarray, target: np.ndarray, tolerance: float, spacing: float = 1.0
) -> float:
    a, b = _surface_distances(pred.astype(bool), target.astype(bool), spacing)
    within = float((a <= tolerance).sum() + (b <= tolerance).sum())
    total = float(a.size + b.size)
    return within / max(total, 1.0)


def chamfer(a: torch.Tensor, b: torch.Tensor) -> float:
    dist = torch.cdist(a, b)
    forward = dist.min(dim=1).values.mean()
    backward = dist.min(dim=0).values.mean()
    return float((forward + backward).item() / 2.0)


def point_to_surface(a: torch.Tensor, b: torch.Tensor) -> float:
    dist = torch.cdist(a, b)
    return float(dist.min(dim=1).values.mean().item())
