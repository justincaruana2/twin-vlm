# Twin-VLM

| Field               | Entry                                                                 |
|---------------------|-----------------------------------------------------------------------|
| Model               | Twin-VLM, patient-specific spinal digital twin                        |
| Venue               | IEEE Journal of Biomedical and Health Informatics                     |
| Datasets            | VerSe 2020 CT, SPIDER v4 lumbar MRI, CTSpine1K CT                      |
| Architecture        | dual-stream 3D ViT-B + BioClinicalBERT, hierarchical contrastive      |
| Components          | text-guided refinement, segmentation decoder, per-vertebra deformation|
| Tasks               | degenerative detection, Pfirmann (5), Modic (4)                       |
| Package             | `twinvlm`                                                             |

## 1. Overview

Twin-VLM aligns volumetric spine imaging with structured clinical text. Two 3D Vision Transformers
encode the CT and MRI streams; a clinical text encoder turns anatomically organized prompts into
embeddings; a three-level contrastive objective (global, regional, local) ties image to text; a
text-guided attention pass refines the visual features; a hierarchical decoder produces vertebra,
disc, and canal masks; a deformation network casts each vertebra into a digital twin; and a grading
head reports degenerative detection plus Pfirmann and Modic severity.

## 2. Installation

pip:

    python -m pip install -e .

conda:

    conda env create -f environment.yml
    conda activate twinvlm

docker:

    docker build -t twinvlm:0.1.0 .

Optional packages for NIfTI data and transformer models:

    python -m pip install -e ".[nifti,text]"

## 3. Package structure

| Stage         | Module               | Role                                                       |
|---------------|----------------------|------------------------------------------------------------|
| rough         | `twinvlm/rough`      | data intake, prompts, augmentation       |
| sawing        | `twinvlm/sawing`     | patch embedding and dual-stream 3D ViT encoder             |
| crown         | `twinvlm/crown`      | clinical text encoder and hierarchical contrastive loss    |
| polishing     | `twinvlm/polishing`  | text-guided cross-modal refinement                         |
| faceting      | `twinvlm/faceting`   | segmentation decoder, deformation field, shape descriptors |
| loupe         | `twinvlm/loupe`      | detection and Pfirmann / Modic grading heads               |
| bezel         | `twinvlm/bezel`      | loss terms and the weighted objective                      |
| assay         | `twinvlm/assay`      | metrics, statistics, evaluation loops                      |
| bench         | `twinvlm/bench`      | optimizer, schedule, training loop                         |
| parcel        | `twinvlm/parcel`     | configuration schema and TOML loader                       |
| counter       | `twinvlm/counter`    | command-line entry points                                  |

The model is assembled in `twinvlm/solitaire.py`.

## 4. Commands

| Verb       | Command                                                  | Outcome                          |
|------------|----------------------------------------------------------|----------------------------------|
| dop        | `twinvlm dop --config parcels/main.toml`                 | report a cohort and sample shape |
| cut        | `twinvlm cut --config parcels/main.toml`                 | train Twin-VLM                   |
| grade      | `twinvlm grade --config parcels/main.toml`               | segmentation and grading metrics |
| appraise   | `twinvlm appraise --config parcels/main.toml`            | twin descriptors for one batch   |
| seal       | `twinvlm seal --config parcels/main.toml --output out.pt`| write a deployable bundle        |

Any field is overridable from the bench, for example `--set optim.epochs=50 --set data.modality=mri`.

## 5. Reported results

The numbers below are values reported in the manuscript. The available code does not establish that these results have been reproduced.

| Facet (table)               | Command                                                          | Reported target                 |
|-----------------------------|------------------------------------------------------------------|---------------------------------|
| VerSe CT segmentation (I)   | `twinvlm grade --config parcels/supplementary_verse_real.toml`   | DSC 0.932, HD95 2.18 mm         |
| SPIDER segmentation (II)    | `twinvlm grade --config parcels/supplementary_spider_seg.toml`   | vertebra DSC 0.918, canal 0.936 |
| Degenerative class. (III)   | `twinvlm grade --config parcels/supplementary_spider_cls.toml`   | AUROC 0.891, F1 0.847           |
| Pfirmann / Modic (IV)       | `twinvlm grade --config parcels/supplementary_spider_grade.toml` | Pfirmann acc 0.841, Modic 0.876 |
| Twin quality (V)            | `twinvlm appraise --config parcels/supplementary_twin_quality.toml` | surface Dice 0.924, r 0.72   |
| Cross-dataset (VI)          | `twinvlm grade --config parcels/supplementary_cross_dataset.toml`| DSC 0.889 on CTSpine1K          |

## 6. Computational settings

| Item              | Value                          |
|-------------------|--------------------------------|
| Training hardware | 4 x NVIDIA A100 80GB           |
| Precision         | fp16 mixed precision           |
| Wall-clock        | about 72 hours, 300 epochs     |
| Effective batch   | 4 per GPU x 4 accum x 4 GPUs   |
| Parameters        | about 312.5M                   |
| Inference (128^3) | 4.2 s, 12.8 GiB, 687 GFLOP/s   |

## 7. Datasets

| Dataset    | Modality | License      | Access                                            |
|------------|----------|--------------|---------------------------------------------------|
| VerSe 2020 | CT       | CC BY-SA 4.0 | https://osf.io/t98fz/ , https://github.com/anjany/verse |
| SPIDER v4  | MRI      | CC BY 4.0    | https://zenodo.org/records/10159290               |
| CTSpine1K  | CT       | CC BY        | https://github.com/MIRACLE-Center/CTSpine1K       |

The NIfTI reader can discover image and label pairs. Dataset-specific adapters for training and evaluation still need to be connected, including the correct labels and patient-level splits.

## 8. Implementation notes

The current text encoder uses a fixed embedding table rather than pretrained BioClinicalBERT weights. See `docs/deviations.md` for implementation details.

## 9. Tests

    make test
    make lint
    make type

The retained tests cover configuration, segmentation metrics, contrastive objectives, and deformation.

## 10. Research use

VerSe, SPIDER, and CTSpine1K are public datasets. The grading head is a research instrument and is not a substitute for radiological assessment.
