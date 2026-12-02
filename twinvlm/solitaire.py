from __future__ import annotations

from typing import TypedDict

import torch
from torch import nn

from twinvlm.bezel.objective import LossParts
from twinvlm.bezel.terms import classification_loss, segmentation_loss, smoothness_penalty
from twinvlm.crown.contrastive import HierarchicalCSE, QueryPool
from twinvlm.crown.text import ClinicalTextEncoder
from twinvlm.faceting.decoder import SegmentationDecoder
from twinvlm.faceting.deform import DeformationField
from twinvlm.faceting.descriptors import shape_irregularity, volume_change
from twinvlm.faceting.twin import canonical_template
from twinvlm.loupe.heads import GradingHead
from twinvlm.parcel.schema import Recipe
from twinvlm.polishing.refine import TextGuidedRefinement
from twinvlm.rough.loaders import Batch
from twinvlm.sawing.encoder import DualStreamEncoder


class TwinOutput(TypedDict):
    seg_logits: torch.Tensor
    detect: torch.Tensor
    pfirmann: torch.Tensor
    modic: torch.Tensor
    displacement: torch.Tensor
    volume_change: torch.Tensor
    shape_irregularity: torch.Tensor
    cse: dict[str, torch.Tensor]


class TwinVLM(nn.Module):
    def __init__(self, recipe: Recipe) -> None:
        super().__init__()
        model = recipe.model
        self.scheme = recipe.data.grade_scheme
        self.smoothing = recipe.loss.label_smoothing
        self.use_refinement = model.use_text_refinement
        self.use_deformation = model.use_deformation
        self.points = model.template_points
        self.regions = model.regions

        self.encoder = DualStreamEncoder(model, recipe.data.input_size)
        self.text = ClinicalTextEncoder(model)
        self.cse = HierarchicalCSE(model, recipe.loss)
        self.refine = TextGuidedRefinement(model.dim)
        self.decoder = SegmentationDecoder(
            model.dim, model.patch_size, model.seg_classes, self.encoder.grid
        )
        self.vertebra_pool = QueryPool(model.dim, model.regions)
        self.deform = DeformationField(model.dim, model.deform_hidden, model.template_points)
        self.head = GradingHead(model)
        self.register_buffer("template", canonical_template(model.template_points))
        self.template: torch.Tensor

    def forward(self, batch: Batch) -> TwinOutput:
        tokens = self.encoder(batch["volume"], batch["modality"])
        text_global = self.text(batch["global_ids"])
        text_region = self.text(batch["region_ids"])
        text_category = self.text(batch["category_ids"])

        cse = self.cse(tokens, text_global, text_region, text_category)

        if self.use_refinement:
            text_set = torch.cat([text_global.unsqueeze(1), text_region, text_category], dim=1)
            refined = self.refine(tokens, text_set)
        else:
            refined = tokens

        seg_logits = self.decoder(refined)
        vertebra = self.vertebra_pool(refined)
        if self.use_deformation:
            displacement = self.deform(vertebra)
        else:
            displacement = tokens.new_zeros(tokens.shape[0], self.regions, self.points, 3)

        heads = self.head(refined)
        return TwinOutput(
            seg_logits=seg_logits,
            detect=heads["detect"],
            pfirmann=heads["pfirmann"],
            modic=heads["modic"],
            displacement=displacement,
            volume_change=volume_change(self.template, displacement),
            shape_irregularity=shape_irregularity(displacement),
            cse=cse,
        )

    def grade_logits(self, output: TwinOutput) -> torch.Tensor:
        if self.scheme == "pfirmann":
            return output["pfirmann"]
        if self.scheme == "modic":
            return output["modic"]
        return output["detect"]

    def grade_target(self, batch: Batch) -> torch.Tensor:
        if self.scheme in {"pfirmann", "modic"}:
            return batch["grade"]
        return batch["label"]

    def loss_parts(self, output: TwinOutput, batch: Batch) -> LossParts:
        segmentation = segmentation_loss(output["seg_logits"], batch["seg"])
        classification = classification_loss(
            self.grade_logits(output), self.grade_target(batch), self.smoothing
        )
        return LossParts(
            segmentation=segmentation,
            cse=output["cse"]["cse"],
            classification=classification,
            smoothness=smoothness_penalty(output["displacement"]),
        )


def build_model(recipe: Recipe) -> TwinVLM:
    return TwinVLM(recipe)
