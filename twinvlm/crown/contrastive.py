from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from twinvlm.parcel.schema import LossSpec, ModelSpec


def info_nce(image: torch.Tensor, text: torch.Tensor, tau: float) -> torch.Tensor:
    image = F.normalize(image, dim=-1)
    text = F.normalize(text, dim=-1)
    logits = image @ text.t() / tau
    target = torch.arange(image.shape[0], device=image.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


class QueryPool(nn.Module):
    def __init__(self, dim: int, num_queries: int) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads=1, batch_first=True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch = tokens.shape[0]
        query = self.queries.unsqueeze(0).expand(batch, -1, -1)
        pooled, _ = self.attn(query, tokens, tokens, need_weights=False)
        return pooled


class HierarchicalCSE(nn.Module):
    def __init__(self, model: ModelSpec, loss: LossSpec) -> None:
        super().__init__()
        self.tau = loss.tau
        self.lambda_g = loss.lambda_g
        self.lambda_r = loss.lambda_r
        self.lambda_l = loss.lambda_l
        self.levels = set(model.cse_levels)
        self.global_proj = nn.Linear(model.dim, model.dim)
        self.region_pool = QueryPool(model.dim, model.regions)
        self.category_pool = QueryPool(model.dim, model.categories)
        self.region_proj = nn.Linear(model.dim, model.dim)
        self.category_proj = nn.Linear(model.dim, model.dim)

    def global_embedding(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.global_proj(tokens.mean(dim=1))

    def forward(
        self,
        tokens: torch.Tensor,
        text_global: torch.Tensor,
        text_region: torch.Tensor,
        text_category: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        zero = tokens.new_zeros(())
        loss_global = zero
        loss_regional = zero
        loss_local = zero

        if "global" in self.levels:
            image_global = self.global_embedding(tokens)
            loss_global = info_nce(image_global, text_global, self.tau)

        if "regional" in self.levels:
            image_region = self.region_proj(self.region_pool(tokens))
            flat_image = image_region.reshape(-1, image_region.shape[-1])
            flat_text = text_region.reshape(-1, text_region.shape[-1])
            loss_regional = info_nce(flat_image, flat_text, self.tau)

        if "local" in self.levels:
            image_category = self.category_proj(self.category_pool(tokens))
            flat_image = image_category.reshape(-1, image_category.shape[-1])
            flat_text = text_category.reshape(-1, text_category.shape[-1])
            loss_local = info_nce(flat_image, flat_text, self.tau)

        total = (
            self.lambda_g * loss_global + self.lambda_r * loss_regional + self.lambda_l * loss_local
        )
        return {
            "cse": total,
            "global": loss_global,
            "regional": loss_regional,
            "local": loss_local,
        }
