from __future__ import annotations

from pathlib import Path

import nibabel as nib
import nibabel.orientations as nibo
import numpy as np

from .profile import DatasetProfile

_DEFAULT_ORIENTATION = "LPS"


def _normalize_nonzero(ch: np.ndarray) -> np.ndarray:
    mask = ch != 0
    if mask.any():
        mu = float(ch[mask].mean())
        sig = max(float(ch[mask].std()), 1e-6)
        out = (ch - mu) / sig
        out[~mask] = 0.0
        return out.astype(np.float32)
    return ch.astype(np.float32)


def load_case(
    case_dir: Path,
    profile: DatasetProfile,
    normalize: bool = True,
    orientation: str = _DEFAULT_ORIENTATION,
) -> tuple[np.ndarray, np.ndarray]:
    prefix = case_dir.name

    nib_vols = []
    for mod in profile.modalities:
        p = case_dir / f"{prefix}-{mod}.nii.gz"
        if not p.exists():
            raise FileNotFoundError(f"Missing modality '{mod}': {p}")
        nib_vols.append(nib.load(str(p)))

    ref = nib_vols[0]
    orig_ornt = nibo.io_orientation(ref.affine)
    tgt_ornt = nibo.axcodes2ornt(tuple(orientation))
    fwd_xfm = nibo.ornt_transform(orig_ornt, tgt_ornt)

    volumes = []
    for nv in nib_vols:
        vol = np.asanyarray(nv.dataobj, dtype=np.float32)
        volumes.append(nibo.apply_orientation(vol, fwd_xfm))

    if normalize:
        volumes = [_normalize_nonzero(v) for v in volumes]

    image = np.stack(volumes, axis=0)

    seg_path = case_dir / f"{prefix}{profile.seg_suffix}.nii.gz"
    if seg_path.exists():
        nib_seg = nib.load(str(seg_path))
        seg = np.asanyarray(nib_seg.dataobj, dtype=np.int32)
        seg = nibo.apply_orientation(seg, fwd_xfm)
        for src, dst in profile.label_remap.items():
            seg = np.where(seg == src, dst, seg)
        seg = seg.astype(np.int64)
    else:
        seg = np.zeros(image.shape[1:], dtype=np.int64)

    return image, seg
