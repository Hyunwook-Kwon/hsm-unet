from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .data.cohorts import CasePaths, aiss_sagittal_cases, spider_cases
from .data.partitions import CohortSplit, build_cohort_split
from .experiments.run_experiment import _normalize_training_case, load_case
from .metrics import SegmentationMetrics, foreground_summary, segmentation_metrics
from .training.checkpoint import load_checkpoint, read_checkpoint_metadata
from .training.runner import ExperimentConfig, UnifiedRunner

CLASS_NAMES = {
    "aiss_sagittal": (
        "background", "posterior_element_a", "posterior_element_b", "vertebral_body",
        "intervertebral_disc", "sacrum",
    ),
    "spider": ("background", "vertebra", "spinal_canal", "intervertebral_disc"),
}
OURS_PALETTE = (0, 50, 100, 150, 200, 255)


def read_config(path: Path) -> dict[str, Any]:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if settings["dataset"] not in CLASS_NAMES:
        raise ValueError("dataset must be aiss_sagittal or spider")
    return settings


def configured_split(settings: dict[str, Any], root: Path) -> CohortSplit:
    split = settings["split"]
    return build_cohort_split(
        settings["dataset"], root, seed=int(split["seed"]),
        train_fraction=float(split.get("train_fraction", 0.0)),
        validation_fraction=float(split.get("validation_fraction", 0.0)),
        test_fraction=float(split.get("test_fraction", 0.0)),
    )


def checkpoint_runner(settings: dict[str, Any], checkpoint: Path, device: str) -> UnifiedRunner:
    metadata = read_checkpoint_metadata(checkpoint)
    model = settings["model"]
    expected = (settings["dataset"], int(model["in_channels"]), int(model["num_classes"]), int(model["base_dim"]))
    actual = (metadata.dataset, metadata.in_channels, metadata.num_classes, metadata.base_dim)
    if expected != actual:
        raise ValueError("checkpoint model metadata differs from the selected configuration")
    runner = UnifiedRunner(ExperimentConfig(
        dataset=metadata.dataset, in_channels=metadata.in_channels,
        num_classes=metadata.num_classes, base_dim=metadata.base_dim, device=device,
    ))
    load_checkpoint(runner.model, checkpoint)
    return runner


def predict_paths(
    runner: UnifiedRunner, paths: tuple[CasePaths, ...], *, postprocess: bool,
    ours_lcc: bool, prediction_dir: Path | None, score: bool,
) -> list[dict[str, Any]]:
    if prediction_dir is not None:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    dataset = runner.config.dataset
    palette = OURS_PALETTE if dataset == "aiss_sagittal" else None
    for paths_for_case in paths:
        source = paths_for_case if score else CasePaths(paths_for_case.case_id, paths_for_case.image, None)
        case = _normalize_training_case(dataset, load_case(source, label_values=palette))
        mask = runner.predict_case(case, postprocess=postprocess, ours_lcc=ours_lcc)
        if prediction_dir is not None:
            np.savez_compressed(prediction_dir / f"{case.case_id}.npz", mask=mask.numpy().astype(np.uint8))
        if score:
            if case.target is None:
                raise ValueError(f"evaluation case {case.case_id} has no target")
            metrics = segmentation_metrics(
                mask, case.target, num_classes=runner.config.num_classes,
                spacing_mm=case.geometry.spacing_zyx_mm,
            )
            records.append({"case_id": case.case_id, **asdict(metrics)})
    return records


def evaluate_checkpoint(
    settings: dict[str, Any], *, checkpoint: Path, root: Path, split: str,
    output: Path, prediction_dir: Path | None, postprocess: bool, ours_lcc: bool,
    device: str,
) -> dict[str, Any]:
    partitions = configured_split(settings, root)
    paths = getattr(partitions, split)
    if not paths:
        raise ValueError(f"no labelled {split} cases for {settings['dataset']}")
    runner = checkpoint_runner(settings, checkpoint, device)
    records = predict_paths(runner, paths, postprocess=postprocess, ours_lcc=ours_lcc,
                            prediction_dir=prediction_dir, score=True)
    count = runner.config.num_classes
    dice = tuple(sum(row["per_class_dice"][index] for row in records) / len(records)
                 for index in range(count))
    hd95 = []
    for index in range(count):
        finite = [row["per_class_hd95"][index] for row in records
                  if row["per_class_hd95"][index] != float("inf")]
        hd95.append(sum(finite) / len(finite) if finite else float("inf"))
    finite = [value for value in hd95 if value != float("inf")]
    aggregate = SegmentationMetrics(dice, tuple(hd95), sum(dice) / count,
                                    sum(finite) / len(finite) if finite else float("inf"))
    foreground = foreground_summary(aggregate)
    summary = {
        "dataset": settings["dataset"], "split": split, "cases": len(records),
        "class_names": CLASS_NAMES[settings["dataset"]],
        "per_class_dice": dice, "per_class_hd95": hd95,
        "mean_dice_including_background": aggregate.mean_dice,
        "foreground_mean_dice": foreground.mean_dice,
        "foreground_mean_hd95": foreground.mean_hd95,
        "distance_unit": "pixel" if settings["dataset"] == "aiss_sagittal" else "mm",
        "ours_lcc": settings["dataset"] == "aiss_sagittal" and postprocess and ours_lcc,
        "postprocess": postprocess,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "per_case_metrics.json").write_text(json.dumps(records, indent=2) + "\n")
    (output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def inference_paths(dataset: str, root: Path) -> tuple[CasePaths, ...]:
    if dataset == "aiss_sagittal":
        paths = aiss_sagittal_cases(root)
        extension = "*.png"
    else:
        paths = spider_cases(root, modality=None)
        extension = "*.mha"
    if not paths:
        paths = tuple(CasePaths(path.stem, path, None) for path in sorted(root.glob(extension)))
    if not paths:
        raise ValueError(f"no {dataset} images found in {root}")
    return paths


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
