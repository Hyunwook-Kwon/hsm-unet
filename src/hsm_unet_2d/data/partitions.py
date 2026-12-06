from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .cohorts import CasePaths, aiss_sagittal_cases, spider_cases
from .spider import read_spider_overview
from .splits import SplitRatios, grouped_split


@dataclass(frozen=True, slots=True)
class CohortSplit:
    train: tuple[CasePaths, ...]
    validation: tuple[CasePaths, ...]
    test: tuple[CasePaths, ...]


def build_cohort_split(
    dataset: str,
    root: Path,
    *,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> CohortSplit:
    if dataset == "aiss_sagittal":
        cases = tuple(case for case in aiss_sagittal_cases(root) if case.target is not None)
        patient_dir = root / "DICOM"
        groups = (
            tuple(sorted(path.name for path in patient_dir.iterdir() if path.is_dir()))
            if patient_dir.exists()
            else tuple(case.case_id.split("_", 1)[0] for case in cases)
        )
        assignment = grouped_split(
            groups,
            ratios=SplitRatios(train_fraction, validation_fraction, test_fraction),
            seed=seed,
        )

        def select(ids: tuple[str, ...]) -> tuple[CasePaths, ...]:
            keep = frozenset(ids)
            return tuple(case for case in cases if case.case_id.split("_", 1)[0] in keep)

        return CohortSplit(select(assignment.train), select(assignment.validation), select(assignment.test))
    if dataset == "spider":
        overview = read_spider_overview(root / "downloads/overview.csv")
        training = frozenset(row.patient_id for row in overview if row.subset == "training")
        validation = frozenset(row.patient_id for row in overview if row.subset != "training")
        if training & validation:
            raise ValueError("SPIDER official subsets share patient IDs")
        cases = tuple(case for case in spider_cases(root, modality=None) if case.target is not None)
        return CohortSplit(
            tuple(case for case in cases if case.case_id.split("_", 1)[0] in training),
            tuple(case for case in cases if case.case_id.split("_", 1)[0] in validation),
            (),
        )
    raise ValueError(f"unknown dataset: {dataset}")
