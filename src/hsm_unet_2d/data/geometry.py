from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class SpatialGeometry:
    shape_zyx: tuple[int, int, int]
    spacing_zyx_mm: tuple[float, float, float]
    affine_ras: Tensor

    def __post_init__(self) -> None:
        depth, height, width = self.shape_zyx
        if min(depth, height, width) <= 0:
            raise InvalidGeometryError(shape_zyx=self.shape_zyx)
        if min(self.spacing_zyx_mm) <= 0:
            raise InvalidSpacingError(spacing_zyx_mm=self.spacing_zyx_mm)
        if self.affine_ras.shape != (4, 4):
            raise InvalidAffineError(shape=tuple(self.affine_ras.shape))


@dataclass(frozen=True, slots=True)
class InvalidGeometryError(Exception):
    shape_zyx: tuple[int, int, int]

    def __str__(self) -> str:
        return f"shape_zyx must be positive, received {self.shape_zyx}"


@dataclass(frozen=True, slots=True)
class InvalidSpacingError(Exception):
    spacing_zyx_mm: tuple[float, float, float]

    def __str__(self) -> str:
        return f"spacing_zyx_mm must be positive, received {self.spacing_zyx_mm}"


@dataclass(frozen=True, slots=True)
class InvalidAffineError(Exception):
    shape: tuple[int, ...]

    def __str__(self) -> str:
        return f"affine_ras must have shape (4, 4), received {self.shape}"


