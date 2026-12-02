from __future__ import annotations

import torch

_TERMS: tuple[str, ...] = (
    "[pad]",
    "[cls]",
    "spine",
    "ct",
    "mri",
    "sagittal",
    "vertebra",
    "disc",
    "canal",
    "endplate",
    "degenerative",
    "spondylosis",
    "pfirmann",
    "modic",
    "grade",
    "normal",
    "mild",
    "moderate",
    "severe",
    "herniation",
    "stenosis",
    "region",
    "level",
    "signal",
    "height",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
)

VOCAB: dict[str, int] = {term: index for index, term in enumerate(_TERMS)}

_MODALITY_TERM: tuple[str, str] = ("ct", "mri")
_SEVERITY: tuple[str, ...] = ("normal", "mild", "moderate", "severe", "severe", "severe")
_CATEGORY_TERM: tuple[str, ...] = ("vertebra", "disc", "canal", "endplate", "spine")


def vocab_size() -> int:
    return len(_TERMS)


def _encode(terms: list[str], num_tokens: int) -> list[int]:
    ids = [VOCAB["[cls]"]] + [VOCAB[t] for t in terms if t in VOCAB]
    ids = ids[:num_tokens]
    ids = ids + [VOCAB["[pad]"]] * (num_tokens - len(ids))
    return ids


def _grade_terms(grade: int) -> list[str]:
    severity = _SEVERITY[min(grade, len(_SEVERITY) - 1)]
    return ["grade", str(grade), severity]


def build_prompts(
    grade: int,
    modality: int,
    scheme: str,
    regions: int,
    categories: int,
    num_tokens: int,
) -> dict[str, torch.Tensor]:
    modality_term = _MODALITY_TERM[modality % 2]
    scheme_term = scheme if scheme in {"pfirmann", "modic"} else "degenerative"

    global_terms = ["spine", modality_term, "sagittal", scheme_term, *_grade_terms(grade)]
    global_ids = _encode(global_terms, num_tokens)

    region_rows: list[list[int]] = []
    for k in range(regions):
        region_terms = ["region", "level", str(min(k, 5)), scheme_term, *_grade_terms(grade)]
        region_rows.append(_encode(region_terms, num_tokens))

    category_rows: list[list[int]] = []
    for c in range(categories):
        cat = _CATEGORY_TERM[c % len(_CATEGORY_TERM)]
        category_terms = [cat, "signal", "height", *_grade_terms(grade)]
        category_rows.append(_encode(category_terms, num_tokens))

    return {
        "global_ids": torch.tensor(global_ids, dtype=torch.long),
        "region_ids": torch.tensor(region_rows, dtype=torch.long),
        "category_ids": torch.tensor(category_rows, dtype=torch.long),
    }
