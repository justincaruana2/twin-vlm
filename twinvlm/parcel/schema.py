from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AugmentSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    rotation_deg: float = 15.0
    scale_min: float = 0.85
    scale_max: float = 1.15
    translation_mm: float = 10.0
    elastic: bool = True
    gamma_min: float = 0.7
    gamma_max: float = 1.5
    noise_sigma: float = 0.05


class DataSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str = "verse"
    modality: str = "ct"
    root: str | None = None
    input_size: int = 128
    voxel_mm: float = 1.0
    hu_clip: tuple[float, float] = (-1000.0, 1500.0)
    grade_scheme: str = "degenerative"
    data_fraction: float = 1.0
    batch_size: int = 4
    num_workers: int = 4
    split: str = "train"
    augment: AugmentSpec = Field(default_factory=AugmentSpec)


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    patch_size: int = 16
    dim: int = 768
    depth: int = 12
    heads: int = 12
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    text_dim: int = 768
    text_encoder: str = "bioclinicalbert"
    text_tokens: int = 24
    regions: int = 5
    categories: int = 3
    seg_classes: int = 4
    num_classes: int = 2
    pfirmann_classes: int = 5
    modic_classes: int = 4
    deform_hidden: int = 128
    template_points: int = 256
    use_text_refinement: bool = True
    use_deformation: bool = True
    cse_levels: tuple[str, ...] = ("global", "regional", "local")


class LossSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tau: float = 0.07
    lambda_g: float = 1.0
    lambda_r: float = 0.5
    lambda_l: float = 0.3
    alpha: float = 0.5
    beta: float = 1.0
    gamma: float = 0.01
    label_smoothing: float = 0.1


class OptimSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lr: float = 1e-3
    warmup_start_lr: float = 1e-4
    warmup_epochs: int = 10
    weight_decay: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    epochs: int = 300
    scheduler: str = "cosine"


class TrainSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    grad_accum: int = 4
    world_size: int = 4
    precision: str = "fp16"
    amp: bool = True
    ema_decay: float = 0.999
    grad_clip: float | None = None
    max_steps: int | None = None
    log_every: int = 10
    ckpt_dir: str = "checkpoints"
    device: str = "auto"


class EvalSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bootstrap_iters: int = 1000
    ci_alpha: float = 0.05
    surface_tolerance_mm: float = 2.0


class Recipe(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = "twinvlm"
    seed: int = 1234
    data: DataSpec = Field(default_factory=DataSpec)
    model: ModelSpec = Field(default_factory=ModelSpec)
    loss: LossSpec = Field(default_factory=LossSpec)
    optim: OptimSpec = Field(default_factory=OptimSpec)
    train: TrainSpec = Field(default_factory=TrainSpec)
    evaluation: EvalSpec = Field(default_factory=EvalSpec)
