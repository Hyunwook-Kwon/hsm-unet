"""Generate abdomen reports from AMOS reference or original-space predicted masks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from hsm_unet.report.metrics import abdomen_metrics as am
from common import add_generation_arguments, write_case

L = am.AMOS_LABELS


def _as_3d_image(image):
    if image is None:
        return None
    arr = np.asarray(image)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    return arr

def _original_roots(root):
    if not root:
        return []
    base = Path(root)
    return [base / "amos22", base]

def find_original_pair(case_id, original_root):
    image_names = [f"{case_id}.nii.gz", f"{case_id}_0000.nii.gz"]
    label_names = [f"{case_id}.nii.gz", f"{case_id}_0000.nii.gz"]
    for root in _original_roots(original_root):
        for img_dir_name, lab_dir_name in (
            ("imagesTr", "labelsTr"),
            ("imagesTr", "labelssTr"),
            ("imagesVa", "labelsVa"),
            ("imagesVa", "labelssVa"),
        ):
            img_dir = root / img_dir_name
            lab_dir = root / lab_dir_name
            if not img_dir.exists() or not lab_dir.exists():
                continue
            for image_name in image_names:
                img = img_dir / image_name
                if not img.exists():
                    continue
                for label_name in label_names:
                    lab = lab_dir / label_name
                    if lab.exists():
                        return img, lab
    return None

def _load_original(pair):
    if nib is None or pair is None:
        return None
    img_path, lab_path = pair
    img_nii = nib.load(str(img_path))
    lab_nii = nib.load(str(lab_path))
    image = np.asanyarray(img_nii.dataobj)
    mask = np.asanyarray(lab_nii.dataobj).astype(int)
    spacing = tuple(float(v) for v in lab_nii.header.get_zooms()[:3])
    return mask, image, spacing, img_path, lab_path

def build_meta(mask, image, case_id, *, spacing=None, source="preprocessed_npz", image_path=None, label_path=None):
    image = _as_3d_image(image)
    vox = {name: int((mask == lid).sum()) for name, lid in L.items()}
    present = sorted(k for k, v in vox.items() if v > 0)
    total = sum(vox.values()) or 1
    meta = {
        "domain": "abdomen",
        "case_id": case_id,
        "metadata_source": source,
        "organs_present": present,
        "organs_absent": sorted(k for k, v in vox.items() if v == 0),
        "organ_voxel_fraction_pct": {k: round(100.0 * v / total, 1) for k, v in vox.items() if v > 0},
    }
    if image_path:
        meta["source_image"] = str(image_path)
    if label_path:
        meta["source_label"] = str(label_path)

    voxel_volume_mm3 = None
    if spacing is not None:
        spacing = tuple(float(v) for v in spacing)
        voxel_volume_mm3 = float(np.prod(spacing))
        meta["spacing_mm"] = [round(v, 6) for v in spacing]
        meta["voxel_volume_mm3"] = round(voxel_volume_mm3, 6)
        meta["organ_volume_mL"] = {
            k: round(v * voxel_volume_mm3 / 1000.0, 2)
            for k, v in vox.items()
        }
        tkv = meta["organ_volume_mL"]["left_kidney"] + meta["organ_volume_mL"]["right_kidney"]
        meta["total_kidney_volume_mL"] = round(tkv, 2) if tkv else None
        meta["aorta_max_diameter_mm"] = am._aorta_max_diameter_mm(mask == L["aorta"], spacing)
        shapes = {}
        for organ in ("liver", "spleen", "left_kidney", "right_kidney", "pancreas"):
            if vox[organ] > 0:
                shapes[organ] = am._shape_features(mask == L[organ], spacing)
        meta["organ_shape"] = shapes
    else:
        meta["spacing_note"] = "AMOS spacing unavailable in .npz; absolute organ volumes and diameters omitted"

    if vox["liver"] and vox["spleen"]:
        if voxel_volume_mm3 is not None:
            lv = meta["organ_volume_mL"]["liver"]
            sv = meta["organ_volume_mL"]["spleen"]
            meta["liver_spleen_volume_ratio"] = round(lv / sv, 2) if sv else None
        else:
            meta["liver_spleen_volume_ratio"] = round(vox["liver"] / vox["spleen"], 2)

    lk, rk = vox["left_kidney"], vox["right_kidney"]
    if lk and rk:
        meta["renal_asymmetry_ratio"] = round(abs(lk - rk) / max(lk, rk), 2)

    if image is not None and image.shape == mask.shape and float(np.nanmin(image)) < -300:
        lhu = float(np.median(image[mask == L["liver"]])) if vox["liver"] else None
        shu = float(np.median(image[mask == L["spleen"]])) if vox["spleen"] else None
        if lhu is not None:
            meta["liver_mean_HU"] = round(lhu, 1)
        if shu is not None:
            meta["spleen_mean_HU"] = round(shu, 1)
        if lhu is not None and shu is not None:
            meta["liver_minus_spleen_HU"] = round(lhu - shu, 1)
    elif image is not None:
        meta["intensity_note"] = "non-HU or shape-mismatched image; HU-dependent findings omitted"
    return meta


def find_original_image(case_id, original_root):
    image_names = [f"{case_id}.nii.gz", f"{case_id}_0000.nii.gz"]
    for root in _original_roots(original_root):
        for img_dir_name in ("imagesTr", "imagesVa"):
            img_dir = root / img_dir_name
            if not img_dir.exists():
                continue
            for image_name in image_names:
                img = img_dir / image_name
                if img.exists():
                    return img
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-dir", default="data/preprocessed/amos22", help="Reference NPZ files containing mask and optional image")
    p.add_argument("--cohort", help='JSON list or {"cases": [...]} manifest')
    p.add_argument("--original-root", default="data/amos22", help="AMOS NIfTI root; optional for reference NPZ evidence")
    p.add_argument("--pred-dir", help="Root containing CASE_pred.nii.gz in original image space")
    p.add_argument("--limit", type=int, default=0)
    add_generation_arguments(p)
    a = p.parse_args(argv)
    if a.mask_source == "predicted" and not a.pred_dir:
        p.error("--pred-dir is required for predicted masks")
    if a.cohort:
        data = json.loads(Path(a.cohort).read_text(encoding="utf-8"))
        cases = data["cases"] if isinstance(data, dict) else data
        cases = [c if isinstance(c, str) else c.get("case_id") or c["cid"] for c in cases]
    elif a.mask_source == "predicted":
        cases = [p.name[:-12] for p in sorted(Path(a.pred_dir).glob("*_pred.nii.gz"))]
    else:
        cases = [p.stem for p in sorted(Path(a.npz_dir).glob("*.npz"))]
    if a.limit:
        cases = cases[:a.limit]
    for cid in cases:
        if a.mask_source == "predicted":
            pred = Path(a.pred_dir) / f"{cid}_pred.nii.gz"
            image = find_original_image(cid, a.original_root)
            meta = am.extract_abdomen_extended(str(pred), str(image) if image else None)
            meta.update(case_id=cid, metadata_source="hsm_unet_pred_mask", source_pred=str(pred))
            if image:
                meta["source_image"] = str(image)
        else:
            loaded = _load_original(find_original_pair(cid, a.original_root))
            if loaded is not None:
                mask, image, spacing, img_path, lab_path = loaded
                meta = build_meta(mask, image, cid, spacing=spacing, source="original_nifti",
                                  image_path=img_path, label_path=lab_path)
            else:
                with np.load(Path(a.npz_dir) / f"{cid}.npz", allow_pickle=True) as z:
                    mask = np.asarray(z["mask"]).astype(int)
                    image = np.asarray(z["image"]) if "image" in z else None
                meta = build_meta(mask, image, cid)
        write_case(a, "abdomen", cid, meta)


if __name__ == "__main__":
    main()
