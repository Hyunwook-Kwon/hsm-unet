from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as connected_components

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from torch import Tensor

SPIDER_FOREGROUND_CLASSES = (1, 2, 3)
VOLUME_RANK = 3


@dataclass(frozen=True, slots=True)
class SpiderPostprocessConfig:
    min_volume_voxels: int = 32
    min_slice_voxels: int = 8
    enabled: bool = True


DEFAULT_SPIDER_POSTPROCESS = SpiderPostprocessConfig()


def postprocess_spider_volume(
    mask: Tensor,
    config: SpiderPostprocessConfig = DEFAULT_SPIDER_POSTPROCESS,
    *,
    foreground_classes: tuple[int, ...] = SPIDER_FOREGROUND_CLASSES,
) -> Tensor:
    if (
        not config.enabled
        or mask.ndim != VOLUME_RANK
        or (config.min_volume_voxels <= 0 and config.min_slice_voxels <= 0)
    ):
        return mask
    array = mask.detach().cpu().numpy().copy()
    if config.min_volume_voxels > 0:
        _remove_small_volume_components(array, foreground_classes, config.min_volume_voxels)
    if config.min_slice_voxels > 0:
        _remove_isolated_slice_components(array, foreground_classes, config.min_slice_voxels)
    return torch.from_numpy(array).to(device=mask.device, dtype=mask.dtype)


def _remove_small_volume_components(
    array: NDArray[np.int64],
    foreground_classes: tuple[int, ...],
    min_voxels: int,
) -> None:
    structure = generate_binary_structure(VOLUME_RANK, VOLUME_RANK)
    for class_index in foreground_classes:
        binary = array == class_index
        labels, count = connected_components(binary, structure=structure)
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel())
        keep = np.zeros(count + 1, dtype=bool)
        keep[1:] = sizes[1:] >= min_voxels
        array[(array == class_index) & ~keep[labels]] = 0


def _remove_isolated_slice_components(
    array: NDArray[np.int64],
    foreground_classes: tuple[int, ...],
    min_voxels: int,
) -> None:
    structure = generate_binary_structure(2, 2)
    depth = array.shape[0]
    for class_index in foreground_classes:
        for index in range(depth):
            plane = array[index] == class_index
            labels, count = connected_components(plane, structure=structure)
            if count == 0:
                continue
            sizes = np.bincount(labels.ravel())
            adjacent = np.zeros(plane.shape, dtype=bool)
            if index > 0:
                adjacent |= array[index - 1] == class_index
            if index + 1 < depth:
                adjacent |= array[index + 1] == class_index
            for component_id in range(1, count + 1):
                if sizes[component_id] >= min_voxels:
                    continue
                component = labels == component_id
                if not np.any(adjacent & component):
                    array[index, component] = 0
