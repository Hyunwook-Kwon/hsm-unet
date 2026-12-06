from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from hsm_unet_2d.data.cohorts import CasePaths, png_label_palette
from hsm_unet_2d.data.metaimage import load_metaimage_case, orient_sagittal_case
from hsm_unet_2d.data.native import NativeCase, load_png_case
from hsm_unet_2d.data.partitions import build_cohort_split
from hsm_unet_2d.data.spider import (
    collapse_spider_target, make_spider_series_records, read_spider_overview,
    spider_training_epoch_selector,
)
from hsm_unet_2d.metrics import SegmentationMetrics, foreground_summary
from hsm_unet_2d.training.checkpoint import CheckpointMetadata, save_checkpoint
from hsm_unet_2d.training.runner import ExperimentConfig, TrainingState, UnifiedRunner

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


class ExperimentError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ExperimentSummary:
    dataset: str
    input_mode: str
    parameters: int
    train_cases: int
    eval_cases: int
    epochs: int
    steps: int
    initial_loss: float
    final_loss: float
    mean_dice: float
    mean_hd95: float


def load_case(paths: CasePaths, *, label_values: tuple[int, ...] | None = None) -> NativeCase:
    if paths.image.suffix == ".mha":
        return orient_sagittal_case(
            load_metaimage_case(paths.image, target_path=paths.target, case_id=paths.case_id)
        )
    return load_png_case(
        paths.image, target_path=paths.target, case_id=paths.case_id, label_values=label_values
    )


def _normalize_training_case(dataset: str, case: NativeCase) -> NativeCase:
    if dataset != "spider" or case.target is None:
        return case
    return NativeCase(case.case_id, case.image, collapse_spider_target(case.target), case.geometry)


def _spider_epoch_paths(
    dataset: str,
    train_paths: tuple[CasePaths, ...],
    validation_paths: tuple[CasePaths, ...],
    root: Path,
    seed: int,
) -> Callable[[int], tuple[CasePaths, ...]] | None:
    if dataset != "spider":
        return None
    overview_path = root / "downloads/overview.csv"
    overview = read_spider_overview(overview_path) if overview_path.exists() else None
    train_records = make_spider_series_records(train_paths, overview=overview, subset="training")
    validation_records = make_spider_series_records(
        validation_paths, overview=overview, subset="validation"
    )
    return spider_training_epoch_selector(train_records, validation_records, seed=seed)


class _LazyCases:
    def __init__(
        self,
        dataset: str,
        paths: tuple[CasePaths, ...],
        palette: tuple[int, ...] | None,
        cache_dir: Path | None = None,
        epoch_paths: Callable[[int], tuple[CasePaths, ...]] | None = None,
    ) -> None:
        self._dataset = dataset
        self._paths = paths
        self._palette = palette
        self._cache_dir = cache_dir
        self._epoch_paths = epoch_paths
        self._epoch = 0
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def __iter__(self) -> Iterator[NativeCase]:
        self._epoch += 1
        selected = self._paths if self._epoch_paths is None else self._epoch_paths(self._epoch)
        for paths in selected:
            cache_path = (
                None if self._cache_dir is None else self._cache_dir / f"{paths.case_id}.pt"
            )
            if cache_path is not None and cache_path.exists():
                payload = torch.load(cache_path, map_location="cpu", weights_only=False)
                yield NativeCase(
                    payload["case_id"],
                    payload["image"].to(dtype=torch.float32),
                    None if payload["target"] is None else payload["target"].to(dtype=torch.int64),
                    payload["geometry"],
                )
                continue
            case = _normalize_training_case(
                self._dataset,
                load_case(paths, label_values=self._palette),
            )
            if cache_path is not None:
                torch.save(
                    {
                        "case_id": case.case_id,
                        "image": case.image.to(dtype=torch.float16),
                        "target": None if case.target is None else case.target.to(dtype=torch.int16),
                        "geometry": case.geometry,
                    },
                    cache_path,
                )
            yield case


def run_experiment(
    dataset: str, *, output_dir: Path, data_root: Path, split_seed: int,
    train_fraction: float, validation_fraction: float, test_fraction: float,
    epochs: int, in_channels: int = 1, num_classes: int = 6, base_dim: int = 16,
    batch_size: int = 1, validation_interval: int = 1, cache_dir: Path | None = None,
    learning_rate: float = 1e-3, device: str = "cuda", patience: int = 50,
) -> ExperimentSummary:
    root = data_root
    split = build_cohort_split(
        dataset, root, train_fraction=train_fraction,
        validation_fraction=validation_fraction, test_fraction=test_fraction, seed=split_seed,
    )
    train_paths, eval_paths = split.train, split.validation
    if not train_paths:
        raise ExperimentError(f"no labelled training cases found under {root}")
    if not eval_paths:
        raise ExperimentError(f"no labelled validation cases found under {root}")
    palette = png_label_palette(train_paths) if dataset == "aiss_sagittal" else None
    if palette is not None and len(palette) != num_classes:
        raise ExperimentError(f"palette {palette} does not match {num_classes} configured classes")
    epoch_paths = _spider_epoch_paths(dataset, train_paths, eval_paths, root, split_seed)
    train_cases = _LazyCases(dataset, train_paths, palette, cache_dir=cache_dir, epoch_paths=epoch_paths)
    eval_cases = _LazyCases(dataset, eval_paths, palette, cache_dir=cache_dir)
    config = ExperimentConfig(
        dataset=dataset, in_channels=in_channels, num_classes=num_classes, base_dim=base_dim,
        batch_size=batch_size, validation_interval=validation_interval, epochs=epochs,
        learning_rate=learning_rate, device=device,
    )
    runner = UnifiedRunner(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.jsonl"
    checkpoint_metadata = CheckpointMetadata(
        dataset, "2d", in_channels, num_classes, 64, 9, epochs, base_dim=base_dim,
    )
    best_validation_dice = float("-inf")
    best_epoch = 0
    start_epoch = 1
    resume_path = output_dir / "resume.pt"
    if resume_path.exists():
        resume = torch.load(resume_path, map_location="cpu", weights_only=False)
        _ = runner.model.load_state_dict(resume["model"])
        runner.load_training_state(TrainingState(resume["optimizer"], resume["scheduler"]))
        start_epoch = int(resume["epoch"]) + 1
        best_epoch = int(resume["best_epoch"])
        best_validation_dice = float(resume["best_validation_dice"])

    def _save_resume(epoch: int) -> None:
        state = runner.training_state()
        torch.save(
            {
                "model": runner.model.state_dict(),
                "optimizer": state.optimizer,
                "scheduler": state.scheduler,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_validation_dice": best_validation_dice,
            },
            resume_path,
        )

    def _record_epoch(epoch: int, mean_loss: float) -> bool:
        nonlocal best_epoch, best_validation_dice
        line = json.dumps({"epoch": epoch, "mean_loss": mean_loss}) + "\n"
        with progress_path.open("a", encoding="utf-8") as handle:
            _ = handle.write(line)
        _ = sys.stdout.write(line)
        _ = sys.stdout.flush()
        save_checkpoint(runner.model, output_dir / "last.pt", checkpoint_metadata)
        if (
            eval_paths
            and validation_interval > 0
            and epoch % validation_interval == 0
        ):
            validation_records = runner.evaluate(eval_cases)
            validation_metrics = tuple(record.metrics for record in validation_records)
            validation = foreground_summary(
                SegmentationMetrics(
                    per_class_dice=tuple(
                        sum(item.per_class_dice[index] for item in validation_metrics)
                        / len(validation_metrics)
                        for index in range(config.num_classes)
                    ),
                    per_class_hd95=tuple(
                        sum(item.per_class_hd95[index] for item in validation_metrics)
                        / len(validation_metrics)
                        for index in range(config.num_classes)
                    ),
                    mean_dice=sum(item.mean_dice for item in validation_metrics)
                    / len(validation_metrics),
                    mean_hd95=sum(item.mean_hd95 for item in validation_metrics)
                    / len(validation_metrics),
                )
            )
            if validation.mean_dice > best_validation_dice:
                best_validation_dice = validation.mean_dice
                best_epoch = epoch
                save_checkpoint(runner.model, output_dir / "best.pt", checkpoint_metadata)
        elif best_epoch == 0:
            best_epoch = epoch
            save_checkpoint(runner.model, output_dir / "best.pt", checkpoint_metadata)
        _save_resume(epoch)
        return patience > 0 and epoch - best_epoch >= patience

    train_result = runner.train(train_cases, on_epoch=_record_epoch, start_epoch=start_epoch)
    evaluations = runner.evaluate(eval_cases) if eval_paths else ()
    mean_dice = (
        sum(item.metrics.mean_dice for item in evaluations) / len(evaluations) if evaluations else 0.0
    )
    finite = [
        item.metrics.mean_hd95 for item in evaluations if item.metrics.mean_hd95 < float("inf")
    ]
    summary = ExperimentSummary(
        dataset=dataset,
        input_mode="2d",
        parameters=sum(p.numel() for p in runner.model.parameters()),
        train_cases=len(train_paths),
        eval_cases=len(eval_paths),
        epochs=train_result.epochs,
        steps=train_result.steps,
        initial_loss=train_result.initial_loss,
        final_loss=train_result.final_loss,
        mean_dice=mean_dice,
        mean_hd95=sum(finite) / len(finite) if finite else float("inf"),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(runner.model, output_dir / "checkpoint.pt", checkpoint_metadata)
    _ = (output_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2) + "\n")
    _ = (output_dir / "best_validation.json").write_text(
        json.dumps(
            {"best_epoch": best_epoch, "foreground_mean_dice": best_validation_dice},
            indent=2,
        )
        + "\n"
    )
    return summary

