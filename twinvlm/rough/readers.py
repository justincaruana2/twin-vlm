from __future__ import annotations

from pathlib import Path
from types import ModuleType

import numpy as np

_SUFFIXES: tuple[str, ...] = (".nii", ".nii.gz")


def _require_nibabel() -> ModuleType:
    try:
        import nibabel
    except ImportError as exc:
        raise RuntimeError(
            "reading VerSe/SPIDER/CTSpine1K volumes requires the optional 'nifti' extra; "
            "install with pip install 'twinvlm[nifti]'"
        ) from exc
    return nibabel


def load_volume(path: str | Path) -> np.ndarray:
    nibabel = _require_nibabel()
    image = nibabel.load(str(path))
    array: np.ndarray = np.asarray(image.get_fdata(), dtype=np.float32)
    return array


def normalise_hu(volume: np.ndarray, low: float, high: float) -> np.ndarray:
    clipped = np.clip(volume, low, high)
    scaled = (clipped - low) / max(high - low, 1e-6)
    return (scaled * 2.0 - 1.0).astype(np.float32)


def discover_cases(root: str | Path) -> list[tuple[Path, Path]]:
    base = Path(root)
    if not base.exists():
        raise RuntimeError(f"dataset root not found: {base}")
    images_dir = base / "images"
    labels_dir = base / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise RuntimeError(
            f"expected '{images_dir.name}' and '{labels_dir.name}' under {base}; "
            "see docs/project-context.md for the dataset URLs"
        )
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(images_dir.iterdir()):
        if not any(image_path.name.endswith(suffix) for suffix in _SUFFIXES):
            continue
        label_path = labels_dir / image_path.name
        if label_path.exists():
            pairs.append((image_path, label_path))
    if not pairs:
        raise RuntimeError(f"no NIfTI image/label pairs discovered under {base}")
    return pairs
