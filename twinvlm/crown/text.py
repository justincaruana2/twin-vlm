from __future__ import annotations

import importlib.util

import torch
from torch import nn

from twinvlm.parcel.schema import ModelSpec
from twinvlm.rough.prompts import vocab_size

_PAD_ID = 0

_VARIANT_SEED: dict[str, int] = {
    "bert-base": 11,
    "biobert": 23,
    "clinicalbert": 31,
    "bioclinicalbert": 47,
}


def transformers_available() -> bool:
    return importlib.util.find_spec("transformers") is not None


def _variant_seed(name: str) -> int:
    return _VARIANT_SEED.get(name, 47)


class ClinicalTextEncoder(nn.Module):
    def __init__(self, model: ModelSpec) -> None:
        super().__init__()
        self.text_dim = model.text_dim
        self.tokens = model.text_tokens
        generator = torch.Generator().manual_seed(_variant_seed(model.text_encoder))
        table = torch.randn(vocab_size(), model.text_dim, generator=generator) * 0.5
        table[_PAD_ID].zero_()
        self.register_buffer("table", table)
        self.table: torch.Tensor
        self.projection = nn.Linear(model.text_dim, model.dim)

    def encode(self, ids: torch.Tensor) -> torch.Tensor:
        lead = ids.shape[:-1]
        flat = ids.reshape(-1, ids.shape[-1])
        embedded = self.table[flat]
        keep = (flat != _PAD_ID).to(embedded.dtype).unsqueeze(-1)
        summed = (embedded * keep).sum(dim=1)
        counts = keep.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        return pooled.reshape(*lead, self.text_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.projection(self.encode(ids))
