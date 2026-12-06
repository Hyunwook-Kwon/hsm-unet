from __future__ import annotations

import numpy as np
import nibabel as nib

AMOS_LABELS = {
    "spleen": 1, "right_kidney": 2, "left_kidney": 3, "gallbladder": 4,
    "esophagus": 5, "liver": 6, "stomach": 7, "aorta": 8, "ivc": 9,
    "pancreas": 10, "right_adrenal": 11, "left_adrenal": 12, "duodenum": 13,
    "bladder": 14, "prostate_uterus": 15,
}


def _shape_features(mask: np.ndarray, spacing) -> dict:
    coords = np.argwhere(mask)
    if coords.shape[0] < 50:
        return {"elongation": None, "flatness": None}
    xyz = (coords * np.array(spacing)).astype(float)
    xyz -= xyz.mean(0)
    cov = np.cov(xyz, rowvar=False)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    ev = np.clip(ev, 1e-9, None)
    return {
        "elongation": round(float((ev[1] / ev[0]) ** 0.5), 3),
        "flatness": round(float((ev[2] / ev[0]) ** 0.5), 3),
    }


def _aorta_max_diameter_mm(mask: np.ndarray, spacing) -> float | None:
    if mask.sum() < 50:
        return None
    sx, sy = spacing[0], spacing[1]
    px_area = sx * sy
    best = 0.0
    for z in range(mask.shape[2]):
        a = int(mask[:, :, z].sum())
        if a:
            d = 2.0 * (a * px_area / np.pi) ** 0.5
            best = max(best, d)
    return round(best, 1)


def extract_abdomen_extended(seg_path, image_path=None) -> dict:
    nii = nib.load(str(seg_path))
    seg = np.asanyarray(nii.dataobj).astype(int)
    spacing = tuple(float(z) for z in nii.header.get_zooms()[:3])
    vox = float(np.prod(spacing))

    vols = {name: round(float((seg == lid).sum()) * vox / 1000.0, 2)
            for name, lid in AMOS_LABELS.items()}
    present = {k: v for k, v in vols.items() if v > 0}

    meta = {
        "domain": "abdomen",
        "organ_volume_mL": vols,
        "organs_present": sorted(present),
        "organs_absent": sorted(k for k, v in vols.items() if v == 0),
    }

    if vols["liver"] and vols["spleen"]:
        meta["liver_spleen_volume_ratio"] = round(vols["liver"] / vols["spleen"], 2)
    tkv = vols["left_kidney"] + vols["right_kidney"]
    meta["total_kidney_volume_mL"] = round(tkv, 2) if tkv else None
    meta["aorta_max_diameter_mm"] = _aorta_max_diameter_mm(seg == AMOS_LABELS["aorta"], spacing)

    shapes = {}
    for organ in ("liver", "spleen", "left_kidney", "right_kidney", "pancreas"):
        if vols[organ] > 0:
            shapes[organ] = _shape_features(seg == AMOS_LABELS[organ], spacing)
    meta["organ_shape"] = shapes

    if image_path:
        try:
            img = np.asanyarray(nib.load(str(image_path)).dataobj)
            liver_hu = float(np.median(img[seg == AMOS_LABELS["liver"]])) if vols["liver"] else None
            spleen_hu = float(np.median(img[seg == AMOS_LABELS["spleen"]])) if vols["spleen"] else None
            meta["liver_mean_HU"] = round(liver_hu, 1) if liver_hu is not None else None
            meta["spleen_mean_HU"] = round(spleen_hu, 1) if spleen_hu is not None else None
            if liver_hu is not None and spleen_hu is not None:
                meta["liver_minus_spleen_HU"] = round(liver_hu - spleen_hu, 1)
        except Exception as exc:
            meta["hu_warning"] = f"{type(exc).__name__}: {exc}"
    return meta
