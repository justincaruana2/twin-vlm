# Project Context — Twin-VLM

    project_name       : twinvlm                                  [HIGH]
    domain             : spinal imaging digital twins;            [HIGH]
                         language-guided segmentation, severity
                         grading of spondylosis (CT + MRI)
    framework          : PyTorch 2.x + plain torch.nn (3D)        [HIGH]
    venue              : IEEE Journal of Biomedical and Health     [HIGH]
                         Informatics (J-BHI)
    primary_datasets   : 3 datasets (see §6)                       [HIGH]
    compute_target     : 4 x NVIDIA A100 80GB, ~72h, fp16          [HIGH]
    hparams_reference  : Sec. IV.B + Appendix I (Tables I-XII)      [HIGH]
    supp_path          : none (single-file manuscript; Appendix I  [HIGH]
                         is bound into the PDF)
    extra_signals      : 2 algorithm boxes; 25 numbered equations;
                         6 ablation studies (Tables VII-XII);
                         frozen BioClinicalBERT text encoder;
                         ImageNet-initialised 3D ViT-B; no public
                         checkpoints; no code repository URL stated

    NEEDS_USER_DECISION: 0
    Build mode: local only (no GitHub publish this run).

## 1. project_name
`twinvlm` — content words from the method acronym Twin-VLM (Visual-Language model for
digital Twins). Source: Title + Abstract, p.1. Confidence HIGH.

## 2. supp_path
`none`. The paper carries its Appendix I (architecture parameter tables) inline; no separate
supplementary file ships with the manuscript. Source: Appendix I, p.8. Confidence HIGH.

## 3. domain
Spinal degenerative disease analysis from volumetric imaging: vertebra / intervertebral disc /
spinal canal segmentation, per-vertebra digital-twin geometry reconstruction, and language-guided
detection + Pfirmann / Modic severity grading of spondylosis. Source: Abstract, Sec. I, p.1-2.
Confidence HIGH.

## 4. framework
PyTorch 2.x with hand-written `torch.nn` 3D modules (3D ViT, 3D conv decoder, deformation network).
The paper describes 3D ViT encoders, multi-head self-attention, a hierarchical 3D conv decoder, and
a learned deformation field — all expressible in plain torch. A 2D backbone library (timm) is not a
fit for the 3D volumetric path, so the encoder is implemented directly. Source: Sec. III, Appendix
I.A. Confidence HIGH.

## 5. venue
IEEE J-BHI. Two-column IEEE Transactions layout, IEEE numeric citation style, "Index Terms",
algorithm/Table numbering, and a Reproducibility statement consistent with J-BHI submissions.
Source: manuscript formatting, p.1; Reproducibility, p.8. Confidence HIGH.

## 6. primary_datasets
All three are public and de-identified (Sec. Ethical Considerations, p.8). Dataset URLs below were
checked for reachability; the two unverifiable OSF identifiers printed in the manuscript text were
discarded in favour of the canonical, reachable VerSe locations (see docs/deviations.md, D1).

| name | modality | role | size | license | access |
|------|----------|------|------|---------|--------|
| VerSe 2020 | CT | vertebra segmentation (Tables I, VII, XI) | 300 subjects / ~4142 vertebrae | CC BY-SA 4.0 | https://osf.io/t98fz/ , https://github.com/anjany/verse |
| SPIDER (v4) | lumbar MRI (T1/T2 sagittal) | disc/canal segmentation, degenerative classification, Pfirmann/Modic grading, twin quality (Tables II-V, VIII-X) | 218 patients / 447 series | CC BY 4.0 | https://zenodo.org/records/10159290 |
| CTSpine1K | CT | cross-dataset generalisation, no fine-tune (Table VI) | 1005 CT volumes | CC BY (per repo) | https://github.com/MIRACLE-Center/CTSpine1K |

Sources: Sec. IV.A, p.5-6; Table VI, p.7. Confidence HIGH. SPIDER ships `radiological_gradings.csv`
(Pfirmann / Modic labels). VerSe and SPIDER official splits are used as published; SPIDER reports on
its 39-patient validation partition.

## 7. compute_target
4 x NVIDIA A100 80GB; ~72 hours wall-clock; fp16 mixed precision; 300 epochs. Per-volume inference
on a 128^3 input: 4.2 s, 12.8 GiB, 687 GFLOP/s; total parameters ~312M. Source: Sec. IV.B, p.6;
Table XII, p.9. Confidence HIGH.

## 8. hparams_reference
Implementation details in Sec. IV.B (p.6); architecture parameter counts in Appendix I.A/I.B (p.8).
Full default set (used verbatim in parcels/main.toml):

- optimizer AdamW, betas (0.9, 0.999), eps 1e-8
- base lr 1e-3, warmup 1e-4 -> 1e-3 over 10 epochs, cosine annealing to 300 epochs
- weight decay 1e-2
- batch 4 per GPU, grad accumulation 4, world size 4 (effective 64)
- precision fp16, 300 epochs
- input volume 128^3, voxel 1.0 mm, HU clip [-1000, 1500] -> [-1, 1]
- 3D ViT-B: patch 16^3, dim 768, depth 12, heads 12, mlp ratio 4.0, dropout 0.1
- text encoder BioClinicalBERT, token dim 768
- contrastive temperature tau 0.07; level weights lambda_g 1.0, lambda_r 0.5, lambda_l 0.3
- total-loss weights alpha 0.5 (CSE), beta 1.0 (cls), gamma 0.01 (smoothness)
- classification label smoothing 0.1

Source: Sec. IV.B, p.6; Eq. (12), (24), p.4-5. Confidence HIGH.

## 9. extra_signals
- Algorithm boxes: 2 (Alg. 1 training loop p.5; Alg. 2 digital-twin generation p.9).
- Numbered equations: 25 (Eq. 1-25), mapped one-to-one in docs/implementation-map.md.
- Ablations: 6 (Tables VII-XII): component cumulative (seg), component cumulative (cls), contrastive
  hierarchy, text-encoder choice, data efficiency, computational efficiency.
- Frozen / pretrained backbones: BioClinicalBERT text encoder; 3D ViT-B initialised from ImageNet.
- Released checkpoints: none stated.
- Code-availability statement: present (Reproducibility, p.8); quoted verbatim only in
  docs/implementation-map.md, kept out of the README per release policy.
- Ethics: VerSe and SPIDER are public and de-identified; no conflict of interest declared (p.8).
