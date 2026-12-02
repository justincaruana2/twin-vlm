from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "parcels" / "main.toml"
VERSE = ROOT / "parcels" / "supplementary_verse_real.toml"
from twinvlm.parcel.load import apply_overrides, load_recipe


def test_extends_inherits_and_overrides() -> None:
    recipe = load_recipe(VERSE)
    assert recipe.data.dataset == "verse"
    assert recipe.data.input_size == 128
    assert recipe.model.dim == 768
    assert recipe.loss.tau == 0.07
    assert recipe.optim.lr == 1e-3


def test_dotted_overrides() -> None:
    recipe = load_recipe(MAIN, ["train.max_steps=5", "model.dim=64", "data.modality=mri"])
    assert recipe.train.max_steps == 5
    assert recipe.model.dim == 64
    assert recipe.data.modality == "mri"


def test_override_requires_equals() -> None:
    with pytest.raises(ValueError):
        apply_overrides({}, ["broken"])


def test_circular_extends(tmp_path: Path) -> None:
    a = tmp_path / "a.toml"
    b = tmp_path / "b.toml"
    a.write_text('extends = "b.toml"\nname = "a"\n')
    b.write_text('extends = "a.toml"\nname = "b"\n')
    with pytest.raises(ValueError):
        load_recipe(a)
