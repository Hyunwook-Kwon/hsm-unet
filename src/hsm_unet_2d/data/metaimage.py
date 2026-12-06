from __future__ import annotations

import zlib
from typing import TYPE_CHECKING, NoReturn

import numpy as np
import torch

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

from hsm_unet_2d.data.geometry import SpatialGeometry

from .native import NativeCase, NativeDataError, same_geometry

THREE_D = 3
FOUR_D = 4
NINE_VALUES = 9


def _fail(reason: str) -> NoReturn:
    raise NativeDataError(reason=reason)


AXIS_DOMINANCE_MINIMUM = 0.9
HEADER_READ_CHUNK = 4096
IDENTITY_DIRECTION = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
DIRECTION_TOLERANCE = 1e-3


def _dominant_permutation(direction: "NDArray[np.float64]") -> "NDArray[np.float64]":
    magnitudes = np.abs(direction)
    assignment = magnitudes.argmax(axis=0)
    if len(set(assignment.tolist())) != THREE_D:
        _fail("TransformMatrix must map each array axis to a distinct anatomical axis")
    if float(magnitudes.max(axis=0).min()) < AXIS_DOMINANCE_MINIMUM:
        _fail("oblique TransformMatrix is too ambiguous for sagittal reorientation")
    permutation = np.zeros_like(direction)
    for column, row in enumerate(assignment.tolist()):
        permutation[row, column] = float(np.sign(direction[row, column]))
    return permutation


def _permutation_sign(direction: "NDArray[np.float64]") -> int:
    sign = 1.0
    matrix = direction.copy()
    size = matrix.shape[0]
    for index in range(size):
        if abs(matrix[index, index]) < 0.5:
            pivot = next(row for row in range(index + 1, size) if abs(matrix[row, index]) > 0.5)
            matrix[[index, pivot]] = matrix[[pivot, index]]
            sign = -sign
        sign *= float(np.sign(matrix[index, index]))
        for row in range(index + 1, size):
            factor = matrix[row, index] / matrix[index, index]
            matrix[row, :] -= factor * matrix[index, :]
    return 1 if sign > 0 else -1


def orient_sagittal_case(case: NativeCase) -> NativeCase:
    if case.image.ndim != FOUR_D or tuple(case.image.shape[1:]) != case.geometry.shape_zyx:
        _fail("sagittal reorientation requires a channel-first 3D volume")
    shape = case.geometry.shape_zyx
    spacing = case.geometry.spacing_zyx_mm
    thickest = max(range(THREE_D), key=lambda index: spacing[index])
    if len({index for index in range(THREE_D) if abs(spacing[index] - spacing[thickest]) < 1e-9}) > 1:
        _fail("sagittal reorientation requires a unique thickest spacing axis")
    direction = case.geometry.affine_ras[:3, :3] / torch.tensor(spacing).flip(0)
    rounded = _dominant_permutation(np.asarray(direction, dtype=np.float64))
    remaining = tuple(sorted({0, 1, 2} - {thickest}))
    sign = _permutation_sign(np.abs(rounded))
    (first, second) = (remaining[0], remaining[1]) if sign > 0 else (remaining[1], remaining[0])
    order = (thickest, first, second)
    image = case.image.permute(0, *(axis + 1 for axis in order)).contiguous()
    target = None if case.target is None else case.target.permute(*order).contiguous()
    old_affine = case.geometry.affine_ras
    affine = old_affine.clone()
    affine[:3, :3] = old_affine[:3, :3][:, list(order)]
    geometry = SpatialGeometry(
        (int(shape[order[0]]), int(shape[order[1]]), int(shape[order[2]])),
        (spacing[order[0]], spacing[order[1]], spacing[order[2]]),
        affine,
    )
    return NativeCase(case.case_id, image, target, geometry)


def load_metaimage_case(
    image_path: Path,
    *,
    target_path: Path | None = None,
    case_id: str | None = None,
) -> NativeCase:
    image_array, geometry = _read_metaimage(image_path)
    target = None
    if target_path is not None:
        target_array, target_geometry = _read_metaimage(target_path, integer=True)
        if not same_geometry(target_geometry, geometry):
            _fail("MetaImage target geometry differs from image geometry")
        target = torch.from_numpy(target_array.astype(np.int64, copy=False)).contiguous()
    image = torch.from_numpy(image_array.astype(np.float32, copy=False)[None]).contiguous()
    return NativeCase(case_id or image_path.stem, image, target, geometry)


def _read_metaimage(
    path: Path,
    *,
    integer: bool = False,
) -> tuple[NDArray[np.float32] | NDArray[np.int64], SpatialGeometry]:
    content = path.read_bytes()
    header, separator, payload = content.partition(b"ElementDataFile = LOCAL")
    if not separator:
        _fail("only LOCAL MetaImage payloads are supported")
    fields = _parse_fields(header.decode("ascii"))
    dimensions_values = tuple(int(value) for value in fields["DimSize"].split())
    if len(dimensions_values) != THREE_D:
        _fail(f"MetaImage must be 3D, got {dimensions_values}")
    dimensions = (dimensions_values[0], dimensions_values[1], dimensions_values[2])
    dtype = _dtype(fields["ElementType"])
    raw_payload = payload.lstrip(b" \t\r\n")
    if fields.get("CompressedData", "False").lower() == "true":
        raw_payload = zlib.decompress(raw_payload)
    data = np.frombuffer(raw_payload, dtype=dtype)
    expected = int(np.prod(dimensions))
    if data.size < expected:
        _fail(f"MetaImage payload has {data.size} values, expected {expected}")
    array_zyx = data[:expected].reshape(tuple(reversed(dimensions))).copy()
    spacing_xyz = _triplet(fields.get("ElementSpacing", "1 1 1"))
    origin_xyz = _triplet(fields.get("Offset", fields.get("Position", "0 0 0")))
    direction = _triplet9(fields.get("TransformMatrix", "1 0 0 0 1 0 0 0 1"))
    lps_to_ras = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    affine = np.eye(4, dtype=np.float32)
    affine[:3, :3] = (
        lps_to_ras @ np.asarray(direction, dtype=np.float32).reshape(3, 3) @ np.diag(spacing_xyz)
    )
    affine[:3, 3] = lps_to_ras @ np.asarray(origin_xyz, dtype=np.float32)
    shape_zyx = (dimensions[2], dimensions[1], dimensions[0])
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    geometry = SpatialGeometry(shape_zyx, spacing_zyx, torch.from_numpy(affine))
    if integer:
        return array_zyx.astype(np.int64, copy=False), geometry
    return array_zyx.astype(np.float32, copy=False), geometry


def read_metaimage_header_fields(path: Path) -> dict[str, str]:
    chunks: list[bytes] = []
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HEADER_READ_CHUNK)
            if not chunk:
                break
            chunks.append(chunk)
            data = b"".join(chunks)
            if b"ElementDataFile" in data:
                header = data.split(b"ElementDataFile", 1)[0]
                return _parse_fields(header.decode("ascii", errors="replace"))
    _fail("MetaImage header is missing ElementDataFile")


def read_metaimage_orientation(path: Path) -> str:
    fields = read_metaimage_header_fields(path)
    anatomical = fields.get("AnatomicalOrientation", "").strip().upper()
    if anatomical == "ASL":
        return "ASL"
    if anatomical == "RAI":
        return "RAI"
    matrix = fields.get("TransformMatrix", "1 0 0 0 1 0 0 0 1")
    values = tuple(float(item) for item in matrix.split())
    if len(values) != NINE_VALUES:
        _fail("MetaImage direction field must have nine values")
    identity = all(
        abs(value - expected) <= DIRECTION_TOLERANCE
        for value, expected in zip(values, IDENTITY_DIRECTION, strict=True)
    )
    return "RAI" if identity else "ASL"


def _parse_fields(header: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in header.splitlines():
        if "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            fields[key] = value
    return fields


def _dtype(element_type: str) -> np.dtype[np.generic]:
    names = {
        "MET_UCHAR": "uint8",
        "MET_CHAR": "int8",
        "MET_USHORT": "uint16",
        "MET_SHORT": "int16",
        "MET_UINT": "uint32",
        "MET_INT": "int32",
        "MET_FLOAT": "float32",
        "MET_DOUBLE": "float64",
    }
    return np.dtype(names[element_type]).newbyteorder("<")


def _triplet(value: str) -> tuple[float, float, float]:
    values = tuple(float(item) for item in value.split())
    if len(values) != THREE_D:
        _fail("MetaImage triplet field must have three values")
    return (values[0], values[1], values[2])


def _triplet9(value: str) -> tuple[float, ...]:
    values = tuple(float(item) for item in value.split())
    if len(values) != NINE_VALUES:
        _fail("MetaImage direction field must have nine values")
    return values
