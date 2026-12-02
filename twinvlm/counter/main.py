from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from twinvlm.assay.grading import evaluate_grading
from twinvlm.assay.segmentation import evaluate_segmentation
from twinvlm.bench.trainer import Trainer
from twinvlm.gauge import get_logger, load_checkpoint, select_device, set_seed
from twinvlm.parcel.load import load_recipe
from twinvlm.parcel.schema import Recipe
from twinvlm.rough.loaders import Sample, build_dataloader, move_batch
from twinvlm.solitaire import build_model


def _recipe(args: argparse.Namespace) -> Recipe:
    return load_recipe(args.config, args.set)


def _val_loader(recipe: Recipe) -> DataLoader[Sample]:
    data = recipe.data.model_copy(update={"split": "val"})
    return build_dataloader(data, recipe.model, recipe.seed)


def _maybe_load(model: torch.nn.Module, weights: str | None, device: torch.device) -> None:
    if weights is None:
        return
    state = load_checkpoint(weights, map_location=str(device))
    model.load_state_dict(state["model"])


def cmd_dop(args: argparse.Namespace) -> int:
    logger = get_logger("counter")
    recipe = _recipe(args)
    loader = build_dataloader(recipe.data, recipe.model, recipe.seed)
    sample = next(iter(loader))
    logger.info(
        "dataset=%s split=%s batches=%d", recipe.data.dataset, recipe.data.split, len(loader)
    )
    logger.info("volume=%s seg=%s", tuple(sample["volume"].shape), tuple(sample["seg"].shape))
    return 0


def cmd_cut(args: argparse.Namespace) -> int:
    logger = get_logger("counter")
    recipe = _recipe(args)
    history = Trainer(recipe).fit()
    logger.info("trained steps=%d final_loss=%.4f", len(history), history[-1])
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    logger = get_logger("counter")
    recipe = _recipe(args)
    device = select_device(recipe.train.device)
    set_seed(recipe.seed)
    model = build_model(recipe).to(device)
    _maybe_load(model, args.weights, device)
    loader = _val_loader(recipe)
    seg = evaluate_segmentation(model, loader, device, recipe.model.seg_classes)
    grade = evaluate_grading(model, loader, device)
    report = {"segmentation": seg, "grading": grade}
    logger.info("metrics %s", json.dumps(report, sort_keys=True))
    return 0


def cmd_appraise(args: argparse.Namespace) -> int:
    logger = get_logger("counter")
    recipe = _recipe(args)
    device = select_device(recipe.train.device)
    set_seed(recipe.seed)
    model = build_model(recipe).to(device)
    _maybe_load(model, args.weights, device)
    loader = build_dataloader(
        recipe.data.model_copy(update={"split": "val"}), recipe.model, recipe.seed
    )
    batch = move_batch(next(iter(loader)), device)
    model.eval()
    with torch.no_grad():
        output = model(batch)
    logger.info(
        "volume_change=%.4f shape_irregularity=%.4f",
        float(output["volume_change"].mean().item()),
        float(output["shape_irregularity"].mean().item()),
    )
    return 0


def cmd_seal(args: argparse.Namespace) -> int:
    logger = get_logger("counter")
    recipe = _recipe(args)
    device = select_device(recipe.train.device)
    model = build_model(recipe).to(device)
    _maybe_load(model, args.weights, device)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "recipe": recipe.model_dump()}, str(target))
    logger.info("sealed bundle -> %s", target)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="twinvlm")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("dop", "cut", "grade", "appraise", "seal"):
        child = sub.add_parser(name)
        child.add_argument("--config", required=True)
        child.add_argument("--set", action="append", default=[])
        if name in {"grade", "appraise", "seal"}:
            child.add_argument("--weights", default=None)
        if name == "seal":
            child.add_argument("--output", default="checkpoints/twinvlm_bundle.pt")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "dop": cmd_dop,
        "cut": cmd_cut,
        "grade": cmd_grade,
        "appraise": cmd_appraise,
        "seal": cmd_seal,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
