from __future__ import annotations

import numpy as np
import torch
from sklearn import metrics
from torch.nn import functional as F
from torch.utils.data import DataLoader

from twinvlm.rough.loaders import Batch, Sample, move_batch
from twinvlm.solitaire import TwinVLM


def _positive_scores(probs: np.ndarray) -> np.ndarray:
    if probs.shape[1] == 2:
        return probs[:, 1]
    return probs


def auroc(probs: np.ndarray, target: np.ndarray) -> float:
    if probs.shape[1] == 2:
        return float(metrics.roc_auc_score(target, probs[:, 1]))
    return float(metrics.roc_auc_score(target, probs, multi_class="ovr", average="macro"))


def auprc(probs: np.ndarray, target: np.ndarray) -> float:
    if probs.shape[1] == 2:
        return float(metrics.average_precision_score(target, probs[:, 1]))
    onehot = np.eye(probs.shape[1])[target]
    return float(metrics.average_precision_score(onehot, probs, average="macro"))


def accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    return float(metrics.accuracy_score(target, pred))


def f1_score(pred: np.ndarray, target: np.ndarray) -> float:
    return float(metrics.f1_score(target, pred, average="macro"))


def balanced_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    return float(metrics.balanced_accuracy_score(target, pred))


def cohen_kappa(pred: np.ndarray, target: np.ndarray) -> float:
    return float(metrics.cohen_kappa_score(target, pred))


def evaluate_grading(
    model: TwinVLM,
    loader: DataLoader[Sample],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    prob_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for raw in loader:
            batch: Batch = move_batch(raw, device)
            output = model(batch)
            batch_probs = F.softmax(model.grade_logits(output), dim=1)
            prob_chunks.append(batch_probs.cpu().numpy())
            target_chunks.append(model.grade_target(batch).cpu().numpy())
    probs = np.concatenate(prob_chunks, axis=0)
    target = np.concatenate(target_chunks, axis=0).astype(np.int64)
    pred = probs.argmax(axis=1)
    result = {
        "accuracy": accuracy(pred, target),
        "f1": f1_score(pred, target),
        "balanced_accuracy": balanced_accuracy(pred, target),
        "kappa": cohen_kappa(pred, target),
    }
    if len(np.unique(target)) > 1:
        result["auroc"] = auroc(probs, target)
        result["auprc"] = auprc(probs, target)
    return result
