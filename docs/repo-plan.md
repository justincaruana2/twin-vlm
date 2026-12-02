# Repo Plan — Twin-VLM

## Directory tree

    twinvlm/
      __init__.py
      solitaire.py            assembled Twin-VLM (wires saw -> crown -> polish -> facet -> loupe)
      gauge.py                seeding, logging, atomic checkpoint IO, device selection
      rough/                  data intake
        __init__.py
        readers.py            guarded NIfTI readers for VerSe / SPIDER / CTSpine1K (nibabel optional)
        prompts.py            structured anatomical text-prompt construction
        augment.py            affine / elastic / intensity augmentation, random crop to 128^3
        loaders.py            torch Dataset + collate; split handling
      sawing/                 volumetric encoder
        __init__.py
        embedding.py          Eq.1 patch embed + 3D positional code
        attention.py          Eq.4-5 multi-head self attention
        transformer.py        Eq.2-3 encoder block
        encoder.py            Eq.6 single + dual-stream ViT-B encoder
      crown/                  language guidance
        __init__.py
        text.py               text embedding table and projection
        contrastive.py        Eq.9-12 hierarchical CSE
      polishing/
        __init__.py
        refine.py             Eq.13 text-guided cross-modal refinement
      faceting/               digital-twin generation
        __init__.py
        decoder.py            Eq.14-15 hierarchical segmentation decoder
        deform.py             Eq.16 per-vertebra deformation network
        twin.py               Eq.17 + Alg.2 twin assembly
        descriptors.py        Eq.19-20 shape descriptors
      loupe/
        __init__.py
        heads.py              Eq.21-23 classification + Pfirmann/Modic grading heads
      bezel/                  loss assembly
        __init__.py
        terms.py              Eq.18, 23, 25 individual loss terms
        objective.py          Eq.24 total objective
      assay/                  metrics + evaluation
        __init__.py
        segmentation.py       Dice / sensitivity + seg eval loop
        geometry.py           HD95 / ASSD / point-to-surface / Chamfer / surface Dice
        grading.py            AUROC / AUPRC / acc / F1 / BA / kappa + cls eval loop
        stats.py              DeLong / bootstrap CI / Pearson r
        profile.py            params / FLOP / latency profile (Table XII)
      bench/                  training engine
        __init__.py
        optim.py              AdamW + warmup-cosine schedule
        trainer.py            Alg.1 loop, AMP, EMA, atomic checkpoint, DDP-ready
      parcel/                 configuration
        __init__.py
        schema.py             pydantic v2 models for the full config tree
        load.py               TOML (tomllib) loader with `extends` composition + dotted overrides
      counter/                CLI
        __init__.py
        main.py               argparse subcommands dop / cut / grade / appraise / seal
    parcels/                  TOML experiment configs (main + ablation_* + supplementary_*)
    appraisals/               pytest suite (varied test kinds)
    benchwork/                launch_cut.sh, launch_grade.sh, prepare_data.sh
    docs/                     project-context.md, implementation-map.md, deviations.md
    assets/
    README.md, LICENSE, pyproject.toml, requirements.txt, environment.yml, Dockerfile,
    Makefile, .gitignore, .pre-commit-config.yaml

There is intentionally no continuous-integration workflow directory in this release.

## Module responsibilities

- `rough` provides image-reading, prompt, and augmentation utilities; dataset-specific loading remains to be connected.
- `sawing` is pure architecture: patch embedding and a from-scratch 3D ViT-B, instantiated twice for
  the CT and MRI streams.
- `crown` carries the language signal: a guarded clinical text encoder and the three-level
  contrastive objective that aligns image and text at global, regional, and local granularity.
- `polishing` applies one cross-attention pass that lets text reshape the visual feature map.
- `faceting` turns refined features into the twin: a segmentation decoder, a deformation network, the
  assembled per-vertebra geometry, and the scalar shape descriptors.
- `loupe` reads the twin: degenerative classification and Pfirmann / Modic grading heads.
- `bezel` holds the loss terms and their weighted sum.
- `assay` measures everything and runs the evaluation loops; `stats` carries the inferential tests.
- `bench` trains; `parcel` configures; `counter` exposes the five verbs.

## Dependencies (pinned in requirements.txt / environment.yml)

torch>=2.1, numpy, scipy, scikit-learn, pandas, pydantic>=2.5, PyYAML (dev only). Optional extras:
nibabel (NIfTI reading), transformers. Dev: pytest, ruff, black, isort,
mypy, pre-commit. tomllib is from the standard library on Python 3.11+.

## Test coverage (appraisals/)

The remaining tests cover segmentation metrics, contrastive objectives, deformation, and TOML configuration.
