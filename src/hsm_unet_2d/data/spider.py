from __future__ import annotations

import csv

import torch
from torch import Tensor
from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING

from hsm_unet_2d.data.metaimage import read_metaimage_orientation

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from hsm_unet_2d.data.cohorts import CasePaths

ASL_ORIENTATION = "ASL"
T2_SPACE_MODALITY = "t2_SPACE"
EPOCH_STRIDE = 1_000_003
_STRATA = ((True, True), (True, False), (False, True), (False, False))


@dataclass(frozen=True, slots=True)
class SpiderSamplingError(Exception):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class SpiderOverviewRow:
    case_id: str
    patient_id: str
    subset: str
    new_file_name: str


@dataclass(frozen=True, slots=True)
class SpiderSeriesRecord:
    paths: CasePaths
    patient_id: str
    modality: str
    orientation: str
    subset: str | None = None

    @property
    def case_id(self) -> str:
        return self.paths.case_id

    @property
    def is_asl(self) -> bool:
        return self.orientation.upper() == ASL_ORIENTATION

    @property
    def is_t2_space(self) -> bool:
        return self.modality == T2_SPACE_MODALITY


def spider_patient_id(case_id: str) -> str:
    return case_id.split("_", 1)[0]


def spider_modality(case_id: str) -> str:
    if "_" not in case_id:
        raise SpiderSamplingError(reason=f"SPIDER case id {case_id!r} has no modality")
    return case_id.split("_", 1)[1]


def read_spider_overview(path: Path) -> tuple[SpiderOverviewRow, ...]:
    rows: list[SpiderOverviewRow] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or "new_file_name" not in reader.fieldnames:
            raise SpiderSamplingError(reason="overview.csv is missing new_file_name")
        if "subset" not in reader.fieldnames:
            raise SpiderSamplingError(reason="overview.csv is missing subset")
        for row in reader:
            name = row["new_file_name"].strip()
            case_id = name.removesuffix(".mha")
            rows.append(
                SpiderOverviewRow(
                    case_id=case_id,
                    patient_id=spider_patient_id(case_id),
                    subset=row["subset"].strip().lower(),
                    new_file_name=name,
                )
            )
    return tuple(rows)


def make_spider_series_records(
    cases: tuple[CasePaths, ...],
    *,
    overview: tuple[SpiderOverviewRow, ...] | None = None,
    orientations: Mapping[str, str] | None = None,
    subset: str | None = None,
) -> tuple[SpiderSeriesRecord, ...]:
    overview_by_id = {row.case_id: row for row in overview} if overview is not None else {}
    records: list[SpiderSeriesRecord] = []
    for case in cases:
        row = overview_by_id.get(case.case_id)
        orientation = (
            orientations[case.case_id]
            if orientations is not None
            else read_metaimage_orientation(case.image)
        )
        records.append(
            SpiderSeriesRecord(
                paths=case,
                patient_id=spider_patient_id(case.case_id),
                modality=spider_modality(case.case_id),
                orientation=orientation,
                subset=row.subset if row is not None else subset,
            )
        )
    return tuple(records)


def sample_spider_training_epoch(
    train: tuple[SpiderSeriesRecord, ...],
    validation: tuple[SpiderSeriesRecord, ...],
    *,
    epoch: int,
    seed: int,
    size: int | None = None,
) -> tuple[CasePaths, ...]:
    if not train:
        raise SpiderSamplingError(reason="training series are required")
    if epoch < 1:
        raise SpiderSamplingError(reason=f"epoch must be >= 1, got {epoch}")
    target_size = len(train) if size is None else size
    if target_size < 1:
        raise SpiderSamplingError(reason=f"sample size must be positive, got {target_size}")
    rng = Random(seed + epoch * EPOCH_STRIDE)
    if not validation:
        ordered = list(train)
        rng.shuffle(ordered)
        return tuple(record.paths for record in _take_from_pool(tuple(ordered), target_size, rng))
    targets = _stratum_targets(validation, target_size)
    pools = _stratum_pools(train)
    assigned: list[SpiderSeriesRecord] = []
    for key in _STRATA:
        assigned.extend(_take_from_pool(pools[key], targets[key], rng))
    shortfall = target_size - len(assigned)
    if shortfall:
        assigned.extend(_fill_shortfall(train, assigned, shortfall, rng))
    rng.shuffle(assigned)
    train_patients = {record.patient_id for record in train}
    if any(record.patient_id not in train_patients for record in assigned):
        raise SpiderSamplingError(reason="sampled series included a non-training patient")
    if len(assigned) != target_size:
        raise SpiderSamplingError(reason="sampled epoch does not have the requested size")
    return tuple(record.paths for record in assigned)


def spider_training_epoch_selector(
    train: tuple[SpiderSeriesRecord, ...],
    validation: tuple[SpiderSeriesRecord, ...],
    *,
    seed: int,
) -> Callable[[int], tuple[CasePaths, ...]]:
    def select(epoch: int) -> tuple[CasePaths, ...]:
        return sample_spider_training_epoch(train, validation, epoch=epoch, seed=seed)

    return select


def _stratum(record: SpiderSeriesRecord) -> tuple[bool, bool]:
    return record.is_asl, record.is_t2_space


def _stratum_pools(
    records: tuple[SpiderSeriesRecord, ...],
) -> dict[tuple[bool, bool], tuple[SpiderSeriesRecord, ...]]:
    grouped: dict[tuple[bool, bool], list[SpiderSeriesRecord]] = {key: [] for key in _STRATA}
    for record in records:
        grouped[_stratum(record)].append(record)
    return {key: tuple(grouped[key]) for key in _STRATA}


def _stratum_targets(
    validation: tuple[SpiderSeriesRecord, ...],
    total: int,
) -> dict[tuple[bool, bool], int]:
    weights = tuple(sum(1 for record in validation if _stratum(record) == key) for key in _STRATA)
    weight_total = sum(weights)
    if weight_total == 0:
        return dict.fromkeys(_STRATA, 0)
    exact = tuple(total * weight / weight_total for weight in weights)
    floors = [int(value) for value in exact]
    remainder = total - sum(floors)
    order = sorted(
        range(len(weights)),
        key=lambda index: exact[index] - floors[index],
        reverse=True,
    )
    for index in order[:remainder]:
        floors[index] += 1
    return {key: floors[index] for index, key in enumerate(_STRATA)}


def _take_from_pool(
    pool: tuple[SpiderSeriesRecord, ...],
    count: int,
    rng: Random,
) -> list[SpiderSeriesRecord]:
    if count <= 0 or not pool:
        return []
    ordered = list(pool)
    rng.shuffle(ordered)
    if count <= len(ordered):
        return ordered[:count]
    repeats, extra = divmod(count, len(ordered))
    return ordered * repeats + ordered[:extra]


def _fill_shortfall(
    train: tuple[SpiderSeriesRecord, ...],
    assigned: list[SpiderSeriesRecord],
    count: int,
    rng: Random,
) -> list[SpiderSeriesRecord]:
    assigned_ids = {record.case_id for record in assigned}
    unused = tuple(record for record in train if record.case_id not in assigned_ids)
    pool = unused or train
    return _take_from_pool(pool, count, rng)


SPIDER_VERTEBRA_MIN = 1
SPIDER_VERTEBRA_MAX = 25
SPIDER_CANAL = 100
SPIDER_PARTIAL_VERTEBRA_MIN = 101
SPIDER_PARTIAL_VERTEBRA_MAX = 125
SPIDER_DISC_MIN = 201
SPIDER_DISC_MAX = 225
SPIDER_BACKGROUND_CLASS = 0
SPIDER_VERTEBRA_CLASS = 1
SPIDER_CANAL_CLASS = 2
SPIDER_DISC_CLASS = 3
SPIDER_CLASSES = 4


def collapse_spider_target(target: Tensor) -> Tensor:
    vertebra = ((target >= SPIDER_VERTEBRA_MIN) & (target <= SPIDER_VERTEBRA_MAX)) | (
        (target >= SPIDER_PARTIAL_VERTEBRA_MIN) & (target <= SPIDER_PARTIAL_VERTEBRA_MAX)
    )
    canal = target == SPIDER_CANAL
    disc = (target >= SPIDER_DISC_MIN) & (target <= SPIDER_DISC_MAX)
    collapsed = torch.zeros_like(target, dtype=torch.int64)
    collapsed[vertebra] = SPIDER_VERTEBRA_CLASS
    collapsed[canal] = SPIDER_CANAL_CLASS
    collapsed[disc] = SPIDER_DISC_CLASS
    return collapsed

