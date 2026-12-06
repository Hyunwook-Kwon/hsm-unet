from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import numpy as np
import torch
from PIL import Image
from torch import Tensor

if TYPE_CHECKING:
    from numpy.typing import NDArray


from hsm_unet_2d.data.geometry import SpatialGeometry

THREE_D = 3
FOUR_D = 4
GEOMETRY_RELATIVE_TOLERANCE = 1e-6
GEOMETRY_ABSOLUTE_TOLERANCE_MM = 1e-4


@dataclass(frozen=True, slots=True)
class NativeDataError(Exception):
    reason: str

    def __str__(self) -> str:
        return self.reason


def _fail(reason: str) -> NoReturn:
    raise NativeDataError(reason=reason)


@dataclass(frozen=True, slots=True)
class NativeCase:
    case_id: str
    image: Tensor
    target: Tensor | None
    geometry: SpatialGeometry

    def __post_init__(self) -> None:
        if self.image.ndim not in (THREE_D, FOUR_D):
            _fail(f"image rank must be 3 or 4, got {self.image.ndim}")
        spatial = (
            tuple(self.image.shape[-THREE_D:])
            if self.image.ndim == FOUR_D
            else (1, *self.image.shape[-2:])
        )
        if spatial != self.geometry.shape_zyx:
            _fail(f"image geometry {spatial} differs from {self.geometry.shape_zyx}")
        if self.target is not None and tuple(self.target.shape) != self.geometry.shape_zyx:
            _fail(f"target shape {tuple(self.target.shape)} differs from {self.geometry.shape_zyx}")


def same_geometry(left: SpatialGeometry, right: SpatialGeometry) -> bool:
    return (
        left.shape_zyx == right.shape_zyx
        and bool(
            np.allclose(
                np.asarray(left.spacing_zyx_mm, dtype=np.float64),
                np.asarray(right.spacing_zyx_mm, dtype=np.float64),
                rtol=GEOMETRY_RELATIVE_TOLERANCE,
                atol=0.0,
            )
        )
        and bool(
            torch.allclose(
                left.affine_ras.to(torch.float64),
                right.affine_ras.to(torch.float64),
                rtol=GEOMETRY_RELATIVE_TOLERANCE,
                atol=GEOMETRY_ABSOLUTE_TOLERANCE_MM,
            )
        )
    )


def load_png_case(
    image_path: Path,
    *,
    target_path: Path | None = None,
    spacing_xy_mm: tuple[float, float] = (1.0, 1.0),
    case_id: str | None = None,
    label_values: tuple[int, ...] | None = None,
) -> NativeCase:
    image_array: NDArray[np.float32] = np.asarray(
        Image.open(image_path).convert("L"), dtype=np.float32
    )
    height, width = (int(value) for value in image_array.shape)
    geometry = SpatialGeometry((1, height, width), (1.0, *spacing_xy_mm), torch.eye(4))
    target = None
    if target_path is not None:
        target_array: NDArray[np.int64] = np.asarray(
            Image.open(target_path).convert("L"), dtype=np.int64
        )
        if target_array.shape != (height, width):
            _fail("PNG image and target shapes differ")
        if label_values is not None:
            target_array = _remap_labels(target_array, label_values)
        target = torch.from_numpy(target_array[None]).contiguous()
    image = torch.from_numpy((image_array / 255.0)[None]).contiguous()
    return NativeCase(case_id or image_path.stem, image, target, geometry)


def _remap_labels(target: NDArray[np.int64], label_values: tuple[int, ...]) -> NDArray[np.int64]:
    remapped = np.full(target.shape, -1, dtype=np.int64)
    for index, value in enumerate(label_values):
        remapped[target == value] = index
    if bool((remapped < 0).any()):
        unexpected = sorted(set(np.unique(target[remapped < 0]).tolist()))
        _fail(f"mask contains intensities outside the configured palette: {unexpected}")
    return remapped
