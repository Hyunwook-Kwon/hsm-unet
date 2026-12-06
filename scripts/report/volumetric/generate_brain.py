"""Generate brain reports from reference or predicted BraTS masks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from common import add_generation_arguments, write_case


def _extent_cm(mask: np.ndarray, spacing) -> dict | None:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    extent_mm = (hi - lo) * np.asarray(spacing, dtype=float)
    return {
        "axis0_cm": round(float(extent_mm[0]) / 10.0, 1),
        "axis1_cm": round(float(extent_mm[1]) / 10.0, 1),
        "axis2_cm": round(float(extent_mm[2]) / 10.0, 1),
        "max_cm": round(float(extent_mm.max()) / 10.0, 1),
    }

def _volumetric(seg_path, case_id):
    nii = nib.load(seg_path); seg = np.asanyarray(nii.dataobj)
    spacing = tuple(float(z) for z in nii.header.get_zooms()[:3])
    vox = float(np.prod(spacing))
    c = {k: int((seg == v).sum()) for k, v in {"NCR": 1, "ED": 2, "ET": 3}.items()}
    wt, tc = c["NCR"] + c["ED"] + c["ET"], c["NCR"] + c["ET"]
    vols_mm3 = {
        "WT": round(wt * vox, 2),
        "TC": round(tc * vox, 2),
        "ET": round(c["ET"] * vox, 2),
        "NC": round(c["NCR"] * vox, 2),
        "ED": round(c["ED"] * vox, 2),
    }
    vols_ml = {k: round(v / 1000.0, 2) for k, v in vols_mm3.items()}
    return {"case_id": case_id,
            "spacing_mm": [round(z, 6) for z in spacing],
            "tumor_volume_mm3": vols_mm3,
            "tumor_volume_mL": vols_ml,
            "tumor_extent_cm": _extent_cm(seg > 0, spacing),
            "enhancement_ratio": round(c["ET"] / wt, 4) if wt else None,
            "necrosis_ratio": round(c["NCR"] / tc, 4) if tc else None,
            "edema_ratio": round(c["ED"] / wt, 4) if wt else None,
            "qc": {"has_tumor": wt > 0},
            "label_meaning": {"WT": "Whole Tumor", "TC": "Tumor Core", "ET": "Enhancing Tumor"}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", required=True, help="JSON list of case IDs")
    p.add_argument("--mask-dir", required=True, help="Mask root, independent of the image root")
    p.add_argument("--mask-pattern", default="{case}/{case}-seg.nii.gz", help="Path relative to --mask-dir; {case} is substituted")
    add_generation_arguments(p, max_tokens=900)
    a = p.parse_args(argv)
    cases = json.loads(Path(a.cohort).read_text(encoding="utf-8"))
    for case in sorted(cases):
        seg = Path(a.mask_dir) / a.mask_pattern.format(case=case)
        meta = _volumetric(str(seg), case)
        write_case(a, "brain", case, meta)


if __name__ == "__main__":
    main()
