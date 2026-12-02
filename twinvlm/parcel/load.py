from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from twinvlm.parcel.schema import Recipe


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        loaded: dict[str, Any] = tomllib.load(handle)
    return loaded


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in over.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _resolve(path: Path, seen: set[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"circular extends chain at {resolved}")
    seen.add(resolved)
    raw = _read_toml(resolved)
    parents = raw.pop("extends", None)
    if parents is None:
        return raw
    names = [parents] if isinstance(parents, str) else list(parents)
    accumulated: dict[str, Any] = {}
    for name in names:
        accumulated = _deep_merge(accumulated, _resolve(resolved.parent / name, seen))
    return _deep_merge(accumulated, raw)


def _coerce(token: str) -> Any:
    lowered = token.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token


def _assign(tree: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cursor = tree
    for part in parts[:-1]:
        nxt = cursor.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[part] = nxt
        cursor = nxt
    cursor[parts[-1]] = value


def apply_overrides(tree: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    out = dict(tree)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item}")
        key, raw = item.split("=", 1)
        _assign(out, key.strip(), _coerce(raw.strip()))
    return out


def load_recipe(path: str | Path, overrides: list[str] | None = None) -> Recipe:
    tree = _resolve(Path(path), set())
    if overrides:
        tree = apply_overrides(tree, overrides)
    return Recipe.model_validate(tree)
