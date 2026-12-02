from __future__ import annotations

from pathlib import Path

import torch
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader

from twinvlm.bench.optim import build_optimizer, build_scheduler
from twinvlm.bezel.objective import total_objective
from twinvlm.gauge import get_logger, save_checkpoint, select_device, set_seed
from twinvlm.parcel.schema import Recipe
from twinvlm.rough.loaders import Batch, Sample, build_dataloader, move_batch
from twinvlm.solitaire import TwinVLM, build_model


class ExponentialMovingAverage:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {name: param.detach().clone() for name, param in model.named_parameters()}

    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            stored = self.shadow[name]
            stored.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)


class Trainer:
    def __init__(self, recipe: Recipe, model: TwinVLM | None = None) -> None:
        self.recipe = recipe
        self.device = select_device(recipe.train.device)
        set_seed(recipe.seed)
        self.model = (model if model is not None else build_model(recipe)).to(self.device)
        self.optimizer = build_optimizer(self.model, recipe.optim)
        self.ema = ExponentialMovingAverage(self.model, recipe.train.ema_decay)
        self.logger = get_logger("bench")
        self.use_amp = recipe.train.amp and self.device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

    def _step_loss(self, batch: Batch) -> torch.Tensor:
        output = self.model(batch)
        parts = self.model.loss_parts(output, batch)
        return total_objective(parts, self.recipe.loss)

    def fit(self, loader: DataLoader[Sample] | None = None) -> list[float]:
        data = (
            loader
            if loader is not None
            else build_dataloader(self.recipe.data, self.recipe.model, self.recipe.seed)
        )
        steps_per_epoch = max(len(data), 1)
        total_steps = self.recipe.optim.epochs * steps_per_epoch
        warmup_steps = self.recipe.optim.warmup_epochs * steps_per_epoch
        scheduler = build_scheduler(self.optimizer, self.recipe.optim, warmup_steps, total_steps)
        accum = max(self.recipe.train.grad_accum, 1)

        history: list[float] = []
        step = 0
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        for _ in range(self.recipe.optim.epochs):
            for raw in data:
                batch: Batch = move_batch(raw, self.device)
                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    loss = self._step_loss(batch) / accum
                self.scaler.scale(loss).backward()
                if (step + 1) % accum == 0:
                    if self.recipe.train.grad_clip is not None:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.recipe.train.grad_clip
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.ema.update(self.model)
                scheduler.step()
                value = float(loss.detach().item()) * accum
                history.append(value)
                if step % self.recipe.train.log_every == 0:
                    self.logger.info("step %d loss %.4f", step, value)
                step += 1
                if self.recipe.train.max_steps is not None and step >= self.recipe.train.max_steps:
                    self._save(step)
                    return history
        self._save(step)
        return history

    def _save(self, step: int) -> None:
        path = Path(self.recipe.train.ckpt_dir) / f"{self.recipe.name}.pt"
        save_checkpoint(
            {
                "step": step,
                "model": self.model.state_dict(),
                "ema": self.ema.shadow,
                "seed": self.recipe.seed,
                "recipe": self.recipe.model_dump(),
            },
            path,
        )
