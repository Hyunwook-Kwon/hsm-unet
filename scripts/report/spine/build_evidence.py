"""Build slice-level lumbar-spine evidence for constrained report generation.

Reference and predicted masks pass through one extraction, so the two report
pathways differ only by the mask. AISS uses its mid-sagittal PNG in pixel units;
SPIDER uses the largest-canal sagittal slice of each oriented series in millimetres.
Descriptor bands are rule-based mask summaries, not diagnoses.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from scipy import ndimage

from hsm_unet_2d.data.metaimage import (
    load_metaimage_case,
    orient_sagittal_case,
    read_metaimage_header_fields,
)
from hsm_unet_2d.data.spider import collapse_spider_target

if TYPE_CHECKING:
    from numpy.typing import NDArray

VERSION = "spine-evidence-v2"
FRAGMENT_FRACTION = 0.2
REDUCED_RELATIVE_HEIGHT = 0.75
CANAL_LOWER_MM = 10.0
CANAL_UPPER_MM = 12.0
MIN_DISCS_FOR_RELATIVE = 3
MIN_COMPONENT_PIXELS = 3
LUMBAR_DISC_LEVELS = 5
AXIS_OUTLIER_FRACTION = 0.75
SAME_LEVEL_FRACTION = 0.5
AXIS_FIT_MIN_POINTS = 4
AISS_VALUES = (0, 50, 100, 150, 200, 255)
AISS_POSTERIOR = ((1, "posterior_element_a"), (2, "posterior_element_b"))
AISS_VERTEBRA, AISS_DISC, AISS_SACRUM = 3, 4, 5
SPIDER_VERTEBRA, SPIDER_CANAL, SPIDER_DISC = 1, 2, 3
SEQUENCES = {"t1": "T1", "t2": "T2", "t2_SPACE": "T2-SPACE"}
NOT_ASSESSED = "not_assessed"
RULES = {
    "fragment_filter": f"components below {FRAGMENT_FRACTION} x the class median area are ignored",
    "partial_levels": "components touching the image border are partially imaged, not measured",
    "spine_axis": f"discs > {AXIS_OUTLIER_FRACTION} x median disc length off column fit dropped",
    "same_level": f"discs < {SAME_LEVEL_FRACTION} x median disc length apart are one level",
    "sacral_anchor": "AISS discs caudal to the sacrum centroid are dropped",
    "disc_levels": f"the {LUMBAR_DISC_LEVELS} most caudal fully imaged discs, D1 = most caudal",
    "mean_height": "component area / long-axis length, length = sqrt(12 x long-axis variance)",
    "relative_height": "mean height / median mean height of the other assessed discs (>= 3 discs)",
    "height_band": f"reduced if relative height < {REDUCED_RELATIVE_HEIGHT}, otherwise preserved",
    "canal_ap": "canal area inside the band spanned by the disc height / disc mean height",
    "canal_band": "below 10 mm, 10 to <12 mm, 12 mm or more",
    "spider_slice": "sagittal slice with the largest canal area in the same mask (centre if none)",
    "spider_caudal": "superior cosine of the in-plane axis from the MetaImage TransformMatrix",
}

Json = dict[str, object]


@dataclass(frozen=True, slots=True)
class _Component:
    area: float
    centroid: NDArray[np.float64]
    height_axis: NDArray[np.float64]
    length: float
    mean_height: float
    on_border: bool


@dataclass(frozen=True, slots=True)
class _SagittalSlice:
    labels: NDArray[np.int64]
    spacing: tuple[float, float]
    caudal: NDArray[np.float64]
    unit: str

    @property
    def pixel_area(self) -> float:
        return self.spacing[0] * self.spacing[1]

    def points(self, label: int) -> NDArray[np.float64]:
        rows, cols = np.nonzero(self.labels == label)
        return np.stack([rows * self.spacing[0], cols * self.spacing[1]], axis=1).astype(np.float64)

    def area(self, label: int) -> float:
        return float((self.labels == label).sum()) * self.pixel_area


@dataclass(frozen=True, slots=True)
class _DiscLevel:
    name: str
    mean_height: float
    relative_height: float | None
    canal_diameter: float | None
    centroid: tuple[float, float]

    @property
    def height_band(self) -> str:
        if self.relative_height is None:
            return NOT_ASSESSED
        return "reduced" if self.relative_height < REDUCED_RELATIVE_HEIGHT else "preserved"


@dataclass(frozen=True, slots=True)
class _Levels:
    levels: list[_DiscLevel]
    partial: int

    @property
    def reduced(self) -> int:
        return sum(level.height_band == "reduced" for level in self.levels)

    @property
    def narrowest_canal(self) -> float | None:
        values = [level.canal_diameter for level in self.levels if level.canal_diameter is not None]
        return min(values) if values else None


@dataclass(frozen=True, slots=True)
class _CaseRef:
    dataset: str
    split: str
    case_id: str


def _dot(points: NDArray[np.float64], vector: NDArray[np.float64]) -> NDArray[np.float64]:
    return (points * vector).sum(axis=-1)


def _components(sagittal: _SagittalSlice, label: int) -> list[_Component]:
    labelled, count = ndimage.label(sagittal.labels == label)
    height, width = sagittal.labels.shape
    found: list[_Component] = []
    for index in range(1, count + 1):
        rows, cols = np.nonzero(labelled == index)
        if rows.size < MIN_COMPONENT_PIXELS:
            continue
        points = np.stack([rows * sagittal.spacing[0], cols * sagittal.spacing[1]], axis=1)
        centroid = points.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov((points - centroid).T))
        length = math.sqrt(12.0 * max(float(eigenvalues[1]), 1e-12))
        area = rows.size * sagittal.pixel_area
        on_border = bool(
            rows.min() == 0
            or cols.min() == 0
            or rows.max() == height - 1
            or cols.max() == width - 1
        )
        found.append(
            _Component(area, centroid, eigenvectors[:, 0], length, area / length, on_border)
        )
    if not found:
        return []
    median_area = float(np.median([component.area for component in found]))
    return [component for component in found if component.area >= FRAGMENT_FRACTION * median_area]


def _along(component: _Component, caudal: NDArray[np.float64]) -> float:
    return float(_dot(component.centroid, caudal))


def _drop_axis_outliers(
    discs: list[_Component], caudal: NDArray[np.float64], limit: float
) -> list[_Component]:
    across = np.array([-caudal[1], caudal[0]])
    kept = list(discs)
    while len(kept) >= AXIS_FIT_MIN_POINTS:
        along = np.array([_along(disc, caudal) for disc in kept])
        offset = np.array([float(_dot(disc.centroid, across)) for disc in kept])
        weights = np.sqrt([disc.area for disc in kept])
        fit = np.polyval(np.polyfit(along, offset, 2, w=weights), along)
        residual = np.abs(offset - fit)
        worst = int(residual.argmax())
        if residual[worst] <= limit:
            break
        del kept[worst]
    return kept


def _merge_same_level(
    discs: list[_Component], caudal: NDArray[np.float64], gap: float
) -> list[_Component]:
    ordered = sorted(discs, key=lambda disc: -_along(disc, caudal))
    groups: list[list[_Component]] = []
    for disc in ordered:
        if groups and _along(groups[-1][-1], caudal) - _along(disc, caudal) < gap:
            groups[-1].append(disc)
        else:
            groups.append([disc])
    return [max(group, key=lambda disc: disc.area) for group in groups]


def _disc_column(
    sagittal: _SagittalSlice, label: int, anchor: float | None
) -> tuple[list[_Component], int]:
    found = _components(sagittal, label)
    if not found:
        return [], 0
    length = float(np.median([disc.length for disc in found]))
    column = _drop_axis_outliers(found, sagittal.caudal, AXIS_OUTLIER_FRACTION * length)
    column = _merge_same_level(column, sagittal.caudal, SAME_LEVEL_FRACTION * length)
    if anchor is not None:
        column = [disc for disc in column if _along(disc, sagittal.caudal) < anchor]
    complete = [disc for disc in column if not disc.on_border]
    return complete, len(column) - len(complete)


def _sacral_anchor(sagittal: _SagittalSlice, label: int) -> float | None:
    sacrum = _components(sagittal, label)
    if not sacrum:
        return None
    return _along(max(sacrum, key=lambda part: part.area), sagittal.caudal)


def _level_name(index: int, total: int) -> str:
    if index == 0:
        return "D1 (most caudal)"
    if index == total - 1:
        return f"D{total} (most cranial)"
    return f"D{index + 1}"


def _canal_band(diameter: float) -> str:
    if diameter < CANAL_LOWER_MM:
        return "below 10 mm"
    if diameter < CANAL_UPPER_MM:
        return "10 to <12 mm"
    return "12 mm or more"


def _canal_diameter(
    canal: NDArray[np.float64], disc: _Component, pixel_area: float
) -> float | None:
    if canal.size == 0:
        return None
    offsets = _dot(canal - disc.centroid, disc.height_axis)
    inside = int((np.abs(offsets) <= disc.mean_height / 2.0).sum())
    return inside * pixel_area / disc.mean_height if inside else None


def _disc_levels(
    sagittal: _SagittalSlice,
    disc_label: int,
    canal_label: int | None,
    anchor: float | None = None,
) -> _Levels:
    discs, partial = _disc_column(sagittal, disc_label, anchor)
    discs = discs[:LUMBAR_DISC_LEVELS]
    heights = [round(disc.mean_height, 1) for disc in discs]
    canal = sagittal.points(canal_label) if canal_label is not None else np.empty((0, 2))
    levels: list[_DiscLevel] = []
    for index, disc in enumerate(discs):
        others = heights[:index] + heights[index + 1 :]
        relative = (
            round(heights[index] / float(np.median(others)), 2)
            if len(others) >= MIN_DISCS_FOR_RELATIVE - 1
            else None
        )
        diameter = (
            _canal_diameter(canal, disc, sagittal.pixel_area) if canal_label is not None else None
        )
        levels.append(
            _DiscLevel(
                _level_name(index, len(discs)),
                heights[index],
                relative,
                None if diameter is None else round(diameter, 1),
                (round(float(disc.centroid[0]), 1), round(float(disc.centroid[1]), 1)),
            )
        )
    return _Levels(levels, partial)


def _disc_json(level: _DiscLevel, unit: str) -> Json:
    relative: object = NOT_ASSESSED if level.relative_height is None else level.relative_height
    return {
        "level": level.name,
        "available": True,
        "measurements": {f"mean_height_{unit}": level.mean_height, "relative_height": relative},
        "descriptors": {"segmentation_state": "present", "height_band": level.height_band},
    }


def _canal_level_json(level: _DiscLevel) -> Json:
    if level.canal_diameter is None:
        return {
            "level": level.name,
            "available": False,
            "measurements": {"anteroposterior_diameter_mm": NOT_ASSESSED},
        }
    return {
        "level": level.name,
        "available": True,
        "measurements": {"anteroposterior_diameter_mm": level.canal_diameter},
        "descriptors": {"ap_band": _canal_band(level.canal_diameter)},
    }


def _structure(
    label_name: str,
    sagittal: _SagittalSlice,
    label: int,
    *,
    extra: tuple[Json, Json] | None = None,
) -> Json:
    area = sagittal.area(label)
    present = area > 0
    measurements: Json = {f"total_area_{sagittal.unit}2": round(area)} if present else {}
    extra_measurements, extra_descriptors = extra or ({}, {})
    state = "present" if present else "absent"
    return {
        "label_name": label_name,
        "available": present,
        "measurements": {**measurements, **extra_measurements},
        "descriptors": {"segmentation_state": state, **extra_descriptors},
    }


def _disc_class(sagittal: _SagittalSlice, label: int, levels: _Levels) -> Json:
    descriptors: Json = {
        "disc_levels_assessed": len(levels.levels),
        "discs_with_reduced_relative_height": levels.reduced,
    }
    return _structure("intervertebral_disc", sagittal, label, extra=({}, descriptors))


def _aiss_evidence(sagittal: _SagittalSlice, study: Json) -> tuple[Json, Json]:
    levels = _disc_levels(sagittal, AISS_DISC, None, _sacral_anchor(sagittal, AISS_SACRUM))
    evidence: Json = {
        "study": study,
        "vertebrae": [_structure("vertebral_body", sagittal, AISS_VERTEBRA)],
        "disc_class": _disc_class(sagittal, AISS_DISC, levels),
        "discs": [_disc_json(level, sagittal.unit) for level in levels.levels],
        "canal": {"available": False, "descriptors": {"segmentation_state": NOT_ASSESSED}},
        "posterior_elements": [_structure(name, sagittal, label) for label, name in AISS_POSTERIOR],
        "sacrum": [_structure("sacrum", sagittal, AISS_SACRUM)],
        "label_contract": {
            "posterior_element_a": "neutral AISS label",
            "posterior_element_b": "neutral AISS label",
            "distance_unit": "pixel",
            "physical_spacing_available": False,
        },
    }
    qc: Json = {
        "discs": len(levels.levels),
        "partial_discs": levels.partial,
        "reduced": levels.reduced,
        "heights": [level.mean_height for level in levels.levels],
        "centroids": [level.centroid for level in levels.levels],
    }
    return evidence, qc


def _spider_evidence(sagittal: _SagittalSlice, study: Json) -> tuple[Json, Json]:
    levels = _disc_levels(sagittal, SPIDER_DISC, SPIDER_CANAL)
    narrowest = levels.narrowest_canal
    narrowest_fields: tuple[Json, Json] | None = (
        None
        if narrowest is None
        else (
            {"narrowest_anteroposterior_diameter_mm": narrowest},
            {"narrowest_ap_band": _canal_band(narrowest)},
        )
    )
    canal = _structure("spinal_canal", sagittal, SPIDER_CANAL, extra=narrowest_fields)
    canal["levels"] = [_canal_level_json(level) for level in levels.levels]
    evidence: Json = {
        "study": study,
        "vertebrae": [_structure("vertebra", sagittal, SPIDER_VERTEBRA)],
        "disc_class": _disc_class(sagittal, SPIDER_DISC, levels),
        "discs": [_disc_json(level, sagittal.unit) for level in levels.levels],
        "canal": canal,
        "label_contract": {"distance_unit": "mm", "physical_spacing_available": True},
    }
    qc: Json = {
        "discs": len(levels.levels),
        "partial_discs": levels.partial,
        "reduced": levels.reduced,
        "narrowest_canal_mm": narrowest,
        "canal_levels_not_assessed": sum(level.canal_diameter is None for level in levels.levels),
        "canal": [level.canal_diameter for level in levels.levels],
        "heights": [level.mean_height for level in levels.levels],
        "centroids": [level.centroid for level in levels.levels],
    }
    return evidence, qc


def _study(case: _CaseRef, source: str, sequence: str, plane: str, unit: str) -> Json:
    return {
        "evidence_id": f"{case.dataset.lower()}-{case.split}-{case.case_id}-{source}",
        "dataset": case.dataset,
        "modality": "MRI",
        "sequence": sequence,
        "anatomy": "lumbar_spine",
        "measurement_plane": plane,
        "source_mask": source,
        "patient_or_series_id": case.case_id,
        "dataset_split": case.split,
        "distance_unit": unit,
        "extraction_version": VERSION,
        "measurement_version": "slice-components-v2",
    }


def _remap_aiss(mask: NDArray[np.integer]) -> NDArray[np.int64]:
    out = np.zeros(mask.shape, dtype=np.int64)
    for index, value in enumerate(AISS_VALUES):
        out[mask == value] = index
    return out


def _build_aiss(
    masks: Path, predictions: Path | None, split: str, suffix: str, output: Path
) -> list[Json]:
    rows: list[Json] = []
    caudal = np.array([1.0, 0.0])
    if predictions is None:
        cases = [(path.name[: -len(suffix + ".png")], None)
                 for path in sorted(masks.glob(f"*{suffix}.png"))]
    else:
        cases = [(path.stem, path) for path in sorted(predictions.glob("*.npz"))]
    for case_id, prediction in cases:
        case = _CaseRef("AISS", split, case_id)
        mask_path = masks / f"{case.case_id}{suffix}.png"
        with Image.open(mask_path) as image:
            reference = _remap_aiss(np.asarray(image))
        sources = [("reference_mask", reference)]
        if prediction is not None:
            with np.load(prediction) as archive:
                predicted = archive["mask"][0].astype(np.int64)
            if predicted.shape != reference.shape:
                raise ValueError(f"{case_id}: prediction {predicted.shape} != reference {reference.shape}")
            sources.append(("predicted_mask", predicted))
        row: Json = {"dataset": case.dataset, "split": split, "case_id": case.case_id}
        for source, labels in sources:
            study = _study(case, source, NOT_ASSESSED, "mid-sagittal slice", "pixel")
            sagittal = _SagittalSlice(labels, (1.0, 1.0), caudal, "px")
            evidence, qc = _aiss_evidence(sagittal, study)
            _write(output / "aiss_sagittal" / split / f"{case.case_id}__{source}.json", evidence)
            row[source] = qc
        rows.append(row)
    return rows


def _oriented_order(
    spacing_zyx: tuple[float, float, float], affine: NDArray[np.float64]
) -> tuple[int, int, int]:
    thickest = max(range(3), key=lambda axis: spacing_zyx[axis])
    direction = affine[:3, :3] / np.asarray(spacing_zyx[::-1])
    assignment = np.abs(direction).argmax(axis=0).tolist()
    inversions = sum(1 for i in range(3) for j in range(i + 1, 3) if assignment[i] > assignment[j])
    first, second = sorted({0, 1, 2} - {thickest})
    return (thickest, first, second) if inversions % 2 == 0 else (thickest, second, first)


def _midsagittal_index(volume: NDArray[np.int64]) -> int:
    canal_area = (volume == SPIDER_CANAL).sum(axis=(1, 2))
    return int(canal_area.argmax()) if canal_area.max() > 0 else volume.shape[0] // 2


def _spider_caudal(image: Path, order: tuple[int, int, int]) -> tuple[int, NDArray[np.float64]]:
    fields = read_metaimage_header_fields(image)
    matrix = [float(value) for value in fields["TransformMatrix"].split()]
    superior = {axis: matrix[(2 - order[axis]) * 3 + 2] for axis in (1, 2)}
    si_axis = max((1, 2), key=lambda axis: abs(superior[axis]))
    caudal = np.zeros(2)
    caudal[si_axis - 1] = -math.copysign(1.0, superior[si_axis])
    return si_axis, caudal


def _build_spider(
    masks: Path, images: Path, predictions: Path | None, split: str, output: Path
) -> list[Json]:
    rows: list[Json] = []
    paths = sorted((predictions or masks).glob("*.npz" if predictions is not None else "*.mha"))
    for path in paths:
        case = _CaseRef("SPIDER", split, path.stem)
        image = images / f"{case.case_id}.mha"
        mask = masks / f"{case.case_id}.mha"
        raw = load_metaimage_case(image, target_path=mask, case_id=case.case_id)
        oriented = orient_sagittal_case(raw)
        if raw.target is None or oriented.target is None:
            message = f"{case.case_id}: reference mask missing"
            raise RuntimeError(message)
        affine = np.asarray(raw.geometry.affine_ras, dtype=np.float64)
        order = _oriented_order(raw.geometry.spacing_zyx_mm, affine)
        if not np.array_equal(raw.target.permute(*order).numpy(), oriented.target.numpy()):
            message = f"{case.case_id}: reproduced orientation differs from orient_sagittal_case"
            raise RuntimeError(message)
        si_axis, caudal = _spider_caudal(image, order)
        reference = collapse_spider_target(oriented.target).numpy()
        sources = [("reference_mask", reference)]
        if predictions is not None:
            with np.load(path) as archive:
                predicted = archive["mask"].astype(np.int64)
            if predicted.shape != reference.shape:
                message = f"{case.case_id}: prediction {predicted.shape} != reference {reference.shape}"
                raise RuntimeError(message)
            sources.append(("predicted_mask", predicted))
        spacing = (oriented.geometry.spacing_zyx_mm[1], oriented.geometry.spacing_zyx_mm[2])
        plane = "mid-sagittal slice (largest canal area)"
        sequence = SEQUENCES[case.case_id.split("_", 1)[1]]
        row: Json = {"dataset": case.dataset, "split": case.split, "case_id": case.case_id}
        row["si_axis"] = si_axis
        for source, volume in sources:
            study = _study(case, source, sequence, plane, "mm")
            study["in_plane_spacing_mm"] = [round(spacing[0], 3), round(spacing[1], 3)]
            index = _midsagittal_index(volume)
            sagittal = _SagittalSlice(volume[index], spacing, caudal, "mm")
            evidence, qc = _spider_evidence(sagittal, study)
            _write(output / "spider" / case.split / f"{case.case_id}__{source}.json", evidence)
            row[source] = {**qc, "slice": index, "slices": volume.shape[0]}
        rows.append(row)
    return rows


def _write(path: Path, payload: Json | list[Json]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--dataset", choices=("aiss_sagittal", "spider"), required=True)
    _ = parser.add_argument("--split", required=True)
    _ = parser.add_argument("--reference-masks", type=Path, required=True)
    _ = parser.add_argument("--predicted-masks", type=Path,
                            help="Directory of class-index NPZ files with a 'mask' array")
    _ = parser.add_argument("--images", type=Path,
                            help="SPIDER image/header directory; required for spider")
    _ = parser.add_argument("--aiss-mask-suffix", default="M",
                            help="Reference PNG stem suffix after the case ID")
    _ = parser.add_argument("--output", type=Path, required=True,
                            help="Evidence directory, usually outputs/spine/evidence")
    args = parser.parse_args()
    for directory in (args.reference_masks, args.predicted_masks, args.images):
        if directory is not None and not directory.is_dir():
            parser.error(f"not a directory: {directory}")
    if args.dataset == "spider":
        if args.images is None:
            parser.error("--images is required for spider")
        rows = _build_spider(args.reference_masks, args.images, args.predicted_masks,
                             args.split, args.output)
    else:
        rows = _build_aiss(args.reference_masks, args.predicted_masks, args.split,
                           args.aiss_mask_suffix, args.output)
    if not rows:
        parser.error("no matching input masks found")
    metadata = args.output / "metadata" / args.dataset / args.split
    _write(metadata / "qc.json", rows)
    _write(metadata / "manifest.json", {"version": VERSION, "rules": RULES, "cases": len(rows)})


if __name__ == "__main__":
    main()
