from __future__ import annotations

from pathlib import Path

import numpy as np
import nibabel as nib

_MYO_DENSITY = 1.05

_REF = {
    "M": {"LVEDVi": 114, "RVEDVi": 126, "LVMi": 71},
    "F": {"LVEDVi": 98, "RVEDVi": 102, "LVMi": 56},
    "POOL": {"LVEDVi": 106, "RVEDVi": 114, "LVMi": 64},
}


def bsa_mosteller(height_cm: float, weight_kg: float) -> float | None:
    if not (height_cm and weight_kg):
        return None
    return round((height_cm * weight_kg / 3600.0) ** 0.5, 3)


def parse_acdc_info(info_cfg_path) -> dict:
    out = {}
    p = Path(info_cfg_path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _phase_volumes(seg_path):
    nii = nib.load(str(seg_path))
    seg = np.asanyarray(nii.dataobj)
    spacing = tuple(float(z) for z in nii.header.get_zooms()[:3])
    vox = float(np.prod(spacing))
    vols = {n: round(float((seg == l).sum()) * vox / 1000.0, 2)
            for n, l in {"RV": 1, "MYO": 2, "LV": 3}.items()}
    return vols, seg, spacing, vox


def _lv_long_axis_mm(seg, spacing, lv_label=3) -> float | None:
    coords = np.argwhere(seg == lv_label)
    if coords.shape[0] < 10:
        return None
    xyz = coords * np.array(spacing)
    xyz = xyz - xyz.mean(0)
    u, s, vt = np.linalg.svd(xyz, full_matrices=False)
    proj = xyz @ vt[0]
    return float(proj.max() - proj.min())


def _mean_wall_thickness_mm(seg, spacing, myo_label=2) -> float | None:
    from scipy.ndimage import distance_transform_edt
    myo = seg == myo_label
    if myo.sum() < 50:
        return None
    dt = distance_transform_edt(myo, sampling=spacing)
    return round(float(dt[myo].mean()) * 2.0, 2)


def extract_cardiac_extended(ed_seg_path, es_seg_path, info_cfg_path=None) -> dict:
    ed, ed_arr, ed_sp, _ = _phase_volumes(ed_seg_path)
    es, es_arr, es_sp, _ = _phase_volumes(es_seg_path)

    lv_edv, lv_esv = ed["LV"], es["LV"]
    rv_edv, rv_esv = ed["RV"], es["RV"]
    myo_ed = ed["MYO"]

    def ef(edv, esv):
        return round((edv - esv) / edv * 100.0, 1) if edv and esv is not None and edv > 0 else None

    lv_ef, rv_ef = ef(lv_edv, lv_esv), ef(rv_edv, rv_esv)
    lv_sv = round(lv_edv - lv_esv, 2) if (lv_edv is not None and lv_esv is not None) else None
    rv_sv = round(rv_edv - rv_esv, 2) if (rv_edv is not None and rv_esv is not None) else None
    lv_mass = round(myo_ed * _MYO_DENSITY, 1) if myo_ed is not None else None

    meta = {
        "domain": "cardiac",
        "LV_EDV_mL": lv_edv, "LV_ESV_mL": lv_esv, "LV_EF": lv_ef, "LV_SV_mL": lv_sv,
        "RV_EDV_mL": rv_edv, "RV_ESV_mL": rv_esv, "RV_EF": rv_ef, "RV_SV_mL": rv_sv,
        "LV_mass_g": lv_mass,
        "stroke_volume_mL": lv_sv,
    }

    if lv_mass is not None and lv_edv:
        meta["lv_mass_to_volume"] = round(lv_mass / lv_edv, 3)
    if rv_edv is not None and lv_edv:
        meta["rv_lv_edv_ratio"] = round(rv_edv / lv_edv, 3)
    if lv_sv and rv_sv:
        meta["sv_mismatch_ratio"] = round(abs(lv_sv - rv_sv) / max(lv_sv, rv_sv), 3)

    L = _lv_long_axis_mm(ed_arr, ed_sp)
    if L and lv_edv:
        sphere_mL = (np.pi / 6.0) * (L ** 3) / 1000.0
        meta["lv_sphericity_index"] = round(lv_edv / sphere_mL, 3) if sphere_mL else None
    meta["wall_thickness_mm"] = _mean_wall_thickness_mm(ed_arr, ed_sp)
    wt_es = _mean_wall_thickness_mm(es_arr, es_sp)
    if meta["wall_thickness_mm"] and wt_es:
        meta["wall_thickening_pct"] = round((wt_es - meta["wall_thickness_mm"]) / meta["wall_thickness_mm"] * 100.0, 1)

    info = parse_acdc_info(info_cfg_path) if info_cfg_path else {}
    bsa = bsa_mosteller(_to_f(info.get("Height")), _to_f(info.get("Weight")))
    sex = (info.get("Sex") or info.get("Gender") or "").upper()[:1]
    meta["BSA_m2"] = bsa
    meta["acdc_group"] = info.get("Group")
    if bsa:
        meta["LVEDVi"] = round(lv_edv / bsa, 1) if lv_edv else None
        meta["LVESVi"] = round(lv_esv / bsa, 1) if lv_esv else None
        meta["RVEDVi"] = round(rv_edv / bsa, 1) if rv_edv else None
        meta["LV_mass_index"] = round(lv_mass / bsa, 1) if lv_mass else None
        ref = _REF.get(sex, _REF["POOL"])
        meta["ref_sex"] = sex if sex in ("M", "F") else "POOL"
        meta["lv_dilated_indexed"] = bool(meta["LVEDVi"] and meta["LVEDVi"] > ref["LVEDVi"])
        meta["rv_dilated_indexed"] = bool(meta["RVEDVi"] and meta["RVEDVi"] > ref["RVEDVi"])
        meta["lv_hypertrophy_indexed"] = bool(meta["LV_mass_index"] and meta["LV_mass_index"] > ref["LVMi"])

    meta["acdc_pattern"] = classify_acdc(meta)
    return meta


def classify_acdc(m: dict) -> str:
    lvef = m.get("LV_EF")
    rvef = m.get("RV_EF")
    dil = m.get("lv_dilated_indexed")
    if dil is None:
        dil = bool(m.get("LV_EDV_mL") and m["LV_EDV_mL"] > 200)
    hyp = m.get("lv_hypertrophy_indexed")
    if hyp is None:
        hyp = bool(m.get("wall_thickness_mm") and m["wall_thickness_mm"] > 12)
    rv_bad = bool((rvef is not None and rvef < 40) or (m.get("rv_lv_edv_ratio") and m["rv_lv_edv_ratio"] > 1.5))

    if dil and lvef is not None and lvef < 40:
        return "DCM"
    if hyp and (lvef is None or lvef >= 50) and not dil:
        return "HCM"
    if lvef is not None and lvef < 40 and not dil and not hyp:
        return "MINF"
    if rv_bad:
        return "RV"
    return "NOR"


def _to_f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
