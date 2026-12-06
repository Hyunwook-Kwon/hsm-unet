from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from pathlib import Path

@dataclass(frozen=True, slots=True)
class CasePaths:
    case_id: str
    image: Path
    target: Path | None


def aiss_sagittal_cases(root: Path) -> tuple[CasePaths, ...]:
    base = root / "Segmentation"
    cases: list[CasePaths] = []
    for image in sorted((base / "Middle_Slice").glob("*.png")):
        target = base / "Masks" / f"{image.stem}M.png"
        cases.append(CasePaths(image.stem, image, target if target.exists() else None))
    return tuple(cases)


def spider_cases(
    root: Path,
    *,
    modality: str | tuple[str, ...] | None = "t2",
    patient_ids: frozenset[str] | None = None,
) -> tuple[CasePaths, ...]:
    images = root / "extracted/images/images"
    masks = root / "extracted/masks/masks"
    cases: list[CasePaths] = []
    candidates = sorted(images.glob("*.mha"))
    for image in candidates:
        series_type = image.stem.split("_", 1)[1]
        selected = (
            modality is None
            or series_type == modality
            or (isinstance(modality, tuple) and series_type in modality)
        )
        if not selected:
            continue
        patient_id = image.stem.split("_", 1)[0]
        if patient_ids is not None and patient_id not in patient_ids:
            continue
        target = masks / image.name
        cases.append(CasePaths(image.stem, image, target if target.exists() else None))
    return tuple(cases)


def png_label_palette(cases: tuple[CasePaths, ...]) -> tuple[int, ...]:
    values: set[int] = set()
    for case in cases:
        if case.target is None:
            continue
        array = np.asarray(Image.open(case.target).convert("L"))
        values.update(int(value) for value in np.unique(array).tolist())
    return tuple(sorted(values))
