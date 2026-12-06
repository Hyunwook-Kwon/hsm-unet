#!/usr/bin/env python3
"""Train the 2D HSM-UNet using a coarse YAML configuration."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import yaml

from hsm_unet_2d.experiments.run_experiment import run_experiment


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    split = settings["split"]
    model = settings["model"]
    optimizer = settings["optimizer"]
    training = settings["training"]
    if optimizer["name"] != "adamw":
        parser.error("optimizer.name must be adamw")
    if training["loss"] != "ce_dice_foreground_aux":
        parser.error("training.loss must be ce_dice_foreground_aux")
    dataset = settings["dataset"]
    if dataset not in {"aiss_sagittal", "spider"}:
        parser.error("dataset must be aiss_sagittal or spider")
    cache_dir = settings.get("cache_dir")
    summary = run_experiment(
        dataset,
        output_dir=args.output or Path("outputs/2d") / dataset,
        data_root=args.data_root or Path(settings["data_root"]),
        train_fraction=float(split.get("train_fraction", 0.0)),
        validation_fraction=float(split.get("validation_fraction", 0.0)),
        test_fraction=float(split.get("test_fraction", 0.0)),
        split_seed=int(split["seed"]),
        epochs=int(training["epochs"]),
        patience=int(training["patience"]),
        batch_size=int(training["batch_size"]),
        validation_interval=int(training["validation_interval"]),
        learning_rate=float(optimizer["learning_rate"]),
        in_channels=int(model["in_channels"]),
        num_classes=int(model["num_classes"]),
        base_dim=int(model["base_dim"]),
        cache_dir=Path(cache_dir) if cache_dir is not None else None,
        device=args.device,
    )
    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
