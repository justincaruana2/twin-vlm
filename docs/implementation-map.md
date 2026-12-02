# Implementation Map — Twin-VLM

This is the single place where paper provenance is recorded. Source files carry no comments and no
docstrings by project policy; every equation, algorithm, table, and ablation traces to its module
here. The workshop subpackages follow a lapidary metaphor: a rough volume is *sawn* into facets,
the *crown* carries the light (language), the surface is *polished* (cross-modal refinement), the
stone is *faceted* into a twin, and the loupe *grades* it.

## Equation -> module

| paper item | computes | file | module |
|------------|----------|------|--------|
| Eq. (1) | volumetric patch embedding `z = p.E + e_pos` | twinvlm/sawing/embedding.py | `VolumetricPatchEmbed` |
| Eq. (2) | residual MHSA block | twinvlm/sawing/transformer.py | `EncoderBlock` |
| Eq. (3) | residual FFN sublayer | twinvlm/sawing/transformer.py | `EncoderBlock` |
| Eq. (4) | multi-head concat + output proj | twinvlm/sawing/attention.py | `MultiHeadSelfAttention` |
| Eq. (5) | scaled dot-product head | twinvlm/sawing/attention.py | `MultiHeadSelfAttention` |
| Eq. (6) | encoder output `F = Xi(I)` | twinvlm/sawing/encoder.py | `VolumeEncoder`, `DualStreamEncoder` |
| Eq. (7) | Text embedding table (not pretrained BioClinicalBERT) | twinvlm/crown/text.py | `ClinicalTextEncoder` |
| Eq. (8) | text projection `T' = T.W_proj` | twinvlm/crown/text.py | `ClinicalTextEncoder` |
| Eq. (9) | global contrastive loss | twinvlm/crown/contrastive.py | `global_contrastive` |
| Eq. (10) | regional contrastive loss | twinvlm/crown/contrastive.py | `regional_contrastive` |
| Eq. (11) | local contrastive loss | twinvlm/crown/contrastive.py | `local_contrastive` |
| Eq. (12) | combined CSE objective | twinvlm/crown/contrastive.py | `HierarchicalCSE` |
| Eq. (13) | text-guided feature refinement | twinvlm/polishing/refine.py | `TextGuidedRefinement` |
| Eq. (14) | decoder upsample + skip | twinvlm/faceting/decoder.py | `SegmentationDecoder` |
| Eq. (15) | softmax segmentation logits | twinvlm/faceting/decoder.py | `SegmentationDecoder` |
| Eq. (16) | per-vertebra deformation field | twinvlm/faceting/deform.py | `DeformationField` |
| Eq. (17) | twin geometry `D = T compose phi` | twinvlm/faceting/twin.py | `assemble_twin` |
| Eq. (18) | deformation smoothness penalty | twinvlm/bezel/terms.py | `smoothness_penalty` |
| Eq. (19) | volume-change descriptor (det J) | twinvlm/faceting/descriptors.py | `volume_change` |
| Eq. (20) | shape-irregularity descriptor | twinvlm/faceting/descriptors.py | `shape_irregularity` |
| Eq. (21) | adaptive-pool features | twinvlm/loupe/heads.py | `GradingHead` |
| Eq. (22) | MLP classification logits | twinvlm/loupe/heads.py | `GradingHead` |
| Eq. (23) | label-smoothed cross-entropy | twinvlm/bezel/terms.py | `classification_loss` |
| Eq. (24) | total objective | twinvlm/bezel/objective.py | `TwinObjective` |
| Eq. (25) | Dice + CE segmentation loss | twinvlm/bezel/terms.py | `segmentation_loss` |

## Algorithm -> module

| paper item | file | module |
|------------|------|--------|
| Alg. 1 (training loop) | twinvlm/bench/trainer.py | `Trainer.fit` |
| Alg. 2 (digital-twin generation) | twinvlm/faceting/twin.py | `generate_twins` |

## Table / ablation -> config + evaluation

| table | content | parcels config | assay path |
|-------|---------|----------------|------------|
| Table I | VerSe CT vertebra segmentation | parcels/main.toml | assay/segmentation.py |
| Table II | SPIDER MRI segmentation (vertebra/disc/canal) | parcels/supplementary_spider_seg.toml | assay/segmentation.py |
| Table III | SPIDER degenerative classification | parcels/supplementary_spider_cls.toml | assay/grading.py |
| Table IV | SPIDER Pfirmann/Modic grading | parcels/supplementary_spider_grade.toml | assay/grading.py |
| Table V | digital-twin quality (P2S/Chamfer/SurfaceDice/r) | parcels/supplementary_twin_quality.toml | assay/geometry.py |
| Table VI | cross-dataset VerSe -> CTSpine1K | parcels/supplementary_cross_dataset.toml | assay/segmentation.py |
| Table VII | ablation: cumulative components (seg) | parcels/ablation_components_seg.toml | assay/segmentation.py |
| Table VIII | ablation: cumulative components (cls) | parcels/ablation_components_cls.toml | assay/grading.py |
| Table IX | ablation: contrastive hierarchy | parcels/ablation_contrastive_hierarchy.toml | assay/grading.py |
| Table X | ablation: text-encoder choice | parcels/ablation_text_encoder.toml | assay/grading.py |
| Table XI | ablation: data efficiency | parcels/ablation_data_efficiency.toml | assay/segmentation.py |
| Table XII | computational efficiency | parcels/ablation_compute_profile.toml | assay/profile.py |

## Metric -> module

| metric | file | module |
|--------|------|--------|
| Dice (DSC), Sensitivity | twinvlm/assay/segmentation.py | `dice_score`, `sensitivity` |
| Hausdorff HD95, ASSD | twinvlm/assay/geometry.py | `hd95`, `assd` |
| AUROC, AUPRC | twinvlm/assay/grading.py | `auroc`, `auprc` |
| Accuracy, F1, balanced accuracy | twinvlm/assay/grading.py | `accuracy`, `f1_score`, `balanced_accuracy` |
| Cohen's kappa | twinvlm/assay/grading.py | `cohen_kappa` |
| Point-to-surface, Chamfer, Surface Dice | twinvlm/assay/geometry.py | `point_to_surface`, `chamfer`, `surface_dice` |
| Pearson r (shape vs grade) | twinvlm/assay/stats.py | `pearson_r` |
| DeLong AUROC test | twinvlm/assay/stats.py | `delong_test` |
| bootstrap CI | twinvlm/assay/stats.py | `bootstrap_ci` |

## Reported headline values (evaluation tolerances stated in README)

- Table I VerSe CT: DSC 0.932, HD95 2.18 mm, ASSD 0.74 mm, Sen 0.928.
- Table II SPIDER: vertebra DSC 0.918, disc DSC 0.892, canal DSC 0.936.
- Table III SPIDER cls: AUROC 0.891, AUPRC 0.869, Acc 0.854, F1 0.847, kappa 0.784.
- Table IV grading: Pfirmann Acc 0.841 / BA 0.823 / kappa 0.795; Modic Acc 0.876 / BA 0.856 / kappa 0.821.
- Table V twin: point-to-surface 0.89 mm, Chamfer 1.24 mm, surface Dice(2mm) 0.924, Volume~Pfirmann r 0.72, Shape~Pfirmann r 0.68.
- Table VI cross-dataset CTSpine1K: DSC 0.889, HD95 3.12 mm, ASSD 1.08 mm, Sen 0.882.
- Table XII: 312.5M params, 4.2 s inference, 12.8 GiB, 687 GFLOP/s on 128^3.

## Code-availability statement (verbatim, Reproducibility, p.8)

> The details of how to implement the models can be found in Section IV and Appendix I. The
> experimental datasets used were publicly available: VerSe and SPIDER v4. Model architecture
> details can be found in subsection I-B. The data splits for training, validation, and testing were
> done according to the official protocol used by the dataset(s). All hyperparameters and training
> procedures used in our experiments are included in this paper.

## Citation

IEEE J-BHI manuscript, "Language-Guided Patient-Specific Spinal Digital Twins for Early Detection
and Severity Grading of Spondylosis" (Twin-VLM). A BibTeX entry is omitted here pending the final
volume/issue/DOI assignment.
