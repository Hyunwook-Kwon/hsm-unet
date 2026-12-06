from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import nibabel as nib
import nibabel.orientations as nibo
import numpy as np
from scipy.ndimage import zoom

from hsm_unet.data.nifti_loader import load_case
from hsm_unet.data.registry import get

import_module("hsm_unet.data.datasets")


@dataclass
class Geometry:
    reference: nib.Nifti1Image
    forward_orientation: np.ndarray
    inverse_orientation: np.ndarray
    lps_shape: tuple[int, int, int]
    crop: tuple[slice, slice, slice]
    factors: tuple[float, float, float]
    processed_shape: tuple[int, int, int]
    enhancing_label: int = 3


def _geometry(reference: nib.Nifti1Image) -> Geometry:
    original = nibo.io_orientation(reference.affine)
    target = nibo.axcodes2ornt(tuple("LPS"))
    forward = nibo.ornt_transform(original, target)
    shape = tuple(reference.shape[int(i)] for i in np.argsort(forward[:, 0]))
    return Geometry(reference, forward, nibo.ornt_transform(target, original), shape,
                    tuple(slice(0, n) for n in shape), (1.0, 1.0, 1.0), shape)


def _oriented(nii: nib.Nifti1Image, dtype) -> np.ndarray:
    geometry = _geometry(nii)
    return nibo.apply_orientation(np.asanyarray(nii.dataobj, dtype=dtype), geometry.forward_orientation)


def preprocess_brats(case_dir: str | Path) -> tuple[np.ndarray, np.ndarray, Geometry]:
    case_dir = Path(case_dir)
    profile = get("brats_gli")
    reference = nib.load(str(case_dir / f"{case_dir.name}-{profile.modalities[0]}.nii.gz"))
    geometry = _geometry(reference)
    image, mask = load_case(case_dir, profile, normalize=True)
    coords = np.argwhere((image != 0).any(axis=0))
    if coords.size:
        geometry.crop = tuple(slice(int(lo), int(hi)) for lo, hi in zip(coords.min(0), coords.max(0) + 1))
    image = image[(slice(None), *geometry.crop)]
    mask = mask[geometry.crop].astype(np.uint8)
    geometry.processed_shape = tuple(mask.shape)
    seg_path = case_dir / f"{case_dir.name}{profile.seg_suffix}.nii.gz"
    if seg_path.exists() and np.any(np.asanyarray(nib.load(str(seg_path)).dataobj) == 4):
        geometry.enhancing_label = 4
    return image, mask, geometry


def preprocess_acdc(image_path: str | Path, mask_path: str | Path | None = None, target_size=None) -> tuple[np.ndarray, np.ndarray | None, Geometry]:
    nii = nib.load(str(image_path))
    geometry = _geometry(nii)
    image = _oriented(nii, np.float32)
    lower, upper = np.percentile(image, (1, 99))
    image = np.clip(image, lower, upper)
    mean = float(image.mean())
    std = float(image.std())
    if std < 1e-6:
        std = 1.0
    image = ((image - mean) / std).astype(np.float32)
    mask = None if mask_path is None else _oriented(nib.load(str(mask_path)), np.uint8)
    image = image[None]
    if target_size is not None:
        import torch
        import torch.nn.functional as functional

        image = functional.interpolate(torch.from_numpy(np.ascontiguousarray(image))[None],
                                       size=tuple(target_size), mode="trilinear", align_corners=False)[0].numpy()
        geometry.processed_shape = tuple(target_size)
        if mask is not None:
            mask = zoom(mask, tuple(o / i for o, i in zip(target_size, mask.shape)), order=0)
    return image, mask, geometry


def forward_label(label: np.ndarray, geometry: Geometry, target_size=None) -> np.ndarray:
    label = nibo.apply_orientation(label, geometry.forward_orientation)[geometry.crop]
    if geometry.factors != (1.0, 1.0, 1.0):
        label = zoom(label, geometry.factors, order=0, mode="nearest")
    if target_size is not None and tuple(label.shape) != tuple(target_size):
        label = zoom(label, tuple(o / i for o, i in zip(target_size, label.shape)), order=0)
    return label.astype(np.uint8, copy=False)


def restore_label(label: np.ndarray, geometry: Geometry) -> nib.Nifti1Image:
    crop_shape = tuple(s.stop - s.start for s in geometry.crop)
    if tuple(label.shape) != crop_shape:
        label = zoom(label, tuple(o / i for o, i in zip(crop_shape, label.shape)), order=0)
    full = np.zeros(geometry.lps_shape, dtype=np.uint8)
    full[geometry.crop] = label
    native = nibo.apply_orientation(full, geometry.inverse_orientation)
    if geometry.enhancing_label == 4:
        native[native == 3] = 4
    header = geometry.reference.header.copy()
    header.set_data_dtype(np.uint8)
    result = nib.Nifti1Image(native, geometry.reference.affine, header)
    result.set_qform(geometry.reference.get_qform(), int(geometry.reference.header["qform_code"]))
    result.set_sform(geometry.reference.get_sform(), int(geometry.reference.header["sform_code"]))
    return result


__all__ = ["Geometry", "forward_label", "preprocess_acdc", "preprocess_brats", "restore_label"]
