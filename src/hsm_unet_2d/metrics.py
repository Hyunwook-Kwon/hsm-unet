from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import TYPE_CHECKING, NoReturn

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from torch import Tensor

THREE_D = 3
PERCENTILE = 95.0


class MetricContractError(ValueError):
    pass


def _fail(reason: str) -> NoReturn:
    raise MetricContractError(reason)


@dataclass(frozen=True, slots=True)
class SegmentationMetrics:
    per_class_dice: tuple[float, ...]
    per_class_hd95: tuple[float, ...]
    mean_dice: float
    mean_hd95: float


def _dice(prediction: NDArray[np.bool_], target: NDArray[np.bool_]) -> float:
    intersection = int(np.count_nonzero(prediction & target))
    denominator = int(np.count_nonzero(prediction)) + int(np.count_nonzero(target))
    return 1.0 if denominator == 0 else 2.0 * intersection / denominator


def surface_mask(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    if not mask.any():
        return mask
    if mask.ndim == THREE_D and mask.shape[0] == 1:
        surface_2d = mask[0] & ~binary_erosion(mask[0], iterations=1, border_value=0)
        return surface_2d[None]
    eroded = binary_erosion(mask, iterations=1, border_value=0)
    return mask & ~eroded


def _edt(surface: NDArray[np.bool_], spacing_mm: tuple[float, float, float]) -> NDArray[np.float64]:
    transform = distance_transform_edt(~surface, sampling=spacing_mm)
    return np.asarray(transform, dtype=np.float64)


def _hd95(
    prediction: NDArray[np.bool_],
    target: NDArray[np.bool_],
    spacing_mm: tuple[float, float, float],
) -> float:
    if not prediction.any() and not target.any():
        return 0.0
    if not prediction.any() or not target.any():
        return inf
    prediction_surface = surface_mask(prediction)
    target_surface = surface_mask(target)
    to_target = _edt(target_surface, spacing_mm)
    to_prediction = _edt(prediction_surface, spacing_mm)
    distances = np.concatenate(
        (to_target[prediction_surface], to_prediction[target_surface]),
    )
    return float(np.percentile(distances, PERCENTILE))


def segmentation_metrics(
    prediction: Tensor,
    target: Tensor,
    *,
    num_classes: int,
    spacing_mm: tuple[float, float, float],
) -> SegmentationMetrics:
    if prediction.shape != target.shape:
        _fail(f"prediction {tuple(prediction.shape)} and target {tuple(target.shape)} differ")
    if prediction.ndim != THREE_D:
        _fail(f"metrics expect (Z,Y,X), got {tuple(prediction.shape)}")
    predicted = prediction.detach().cpu().numpy()
    reference = target.detach().cpu().numpy()
    dice: list[float] = []
    hd95: list[float] = []
    for class_index in range(num_classes):
        predicted_mask = predicted == class_index
        reference_mask = reference == class_index
        dice.append(_dice(predicted_mask, reference_mask))
        hd95.append(_hd95(predicted_mask, reference_mask, spacing_mm))
    finite = tuple(value for value in hd95 if value != inf)
    return SegmentationMetrics(
        per_class_dice=tuple(dice),
        per_class_hd95=tuple(hd95),
        mean_dice=sum(dice) / len(dice),
        mean_hd95=inf if not finite else sum(finite) / len(finite),
    )


@dataclass(frozen=True, slots=True)
class ForegroundMetrics:
    per_class_dice: tuple[float, ...]
    per_class_hd95: tuple[float, ...]
    mean_dice: float
    mean_hd95: float


def foreground_summary(metrics: SegmentationMetrics) -> ForegroundMetrics:
    dice = metrics.per_class_dice[1:]
    hd95 = metrics.per_class_hd95[1:]
    if not dice:
        _fail("metrics contain no foreground classes")
    finite = tuple(value for value in hd95 if value != inf)
    return ForegroundMetrics(
        per_class_dice=dice,
        per_class_hd95=hd95,
        mean_dice=sum(dice) / len(dice),
        mean_hd95=inf if not finite else sum(finite) / len(finite),
    )
