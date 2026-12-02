from __future__ import annotations

from typing import TypedDict

import torch
from torch.utils.data import DataLoader, Dataset

from twinvlm.parcel.schema import DataSpec, ModelSpec


class Sample(TypedDict):
    volume: torch.Tensor
    seg: torch.Tensor
    modality: torch.Tensor
    grade: torch.Tensor
    label: torch.Tensor
    global_ids: torch.Tensor
    region_ids: torch.Tensor
    category_ids: torch.Tensor


class Batch(TypedDict):
    volume: torch.Tensor
    seg: torch.Tensor
    modality: torch.Tensor
    grade: torch.Tensor
    label: torch.Tensor
    global_ids: torch.Tensor
    region_ids: torch.Tensor
    category_ids: torch.Tensor


def collate(samples: list[Sample]) -> Batch:
    return Batch(
        volume=torch.stack([s["volume"] for s in samples]),
        seg=torch.stack([s["seg"] for s in samples]),
        modality=torch.stack([s["modality"] for s in samples]),
        grade=torch.stack([s["grade"] for s in samples]),
        label=torch.stack([s["label"] for s in samples]),
        global_ids=torch.stack([s["global_ids"] for s in samples]),
        region_ids=torch.stack([s["region_ids"] for s in samples]),
        category_ids=torch.stack([s["category_ids"] for s in samples]),
    )


def build_dataset(data: DataSpec, model: ModelSpec, seed: int) -> Dataset[Sample]:
    raise NotImplementedError(
        f"Dataset adapter for '{data.dataset}' is not connected to the training pipeline. "
        "Implement the dataset-specific image, mask, grade, and split loader before use."
    )


def build_dataloader(data: DataSpec, model: ModelSpec, seed: int) -> DataLoader[Sample]:
    dataset = build_dataset(data, model, seed)
    return DataLoader(
        dataset,
        batch_size=data.batch_size,
        shuffle=data.split == "train",
        num_workers=data.num_workers,
        collate_fn=collate,
        drop_last=data.split == "train",
    )


def move_batch(batch: Batch, device: torch.device) -> Batch:
    return Batch(
        volume=batch["volume"].to(device),
        seg=batch["seg"].to(device),
        modality=batch["modality"].to(device),
        grade=batch["grade"].to(device),
        label=batch["label"].to(device),
        global_ids=batch["global_ids"].to(device),
        region_ids=batch["region_ids"].to(device),
        category_ids=batch["category_ids"].to(device),
    )
