"""Extract deterministic metadata and ontology findings from reference/predicted masks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from hsm_unet.report import ontology


def _brain_volumetric(seg_path: str, case_id: str) -> dict:
    nii = nib.load(seg_path)
    seg = np.asanyarray(nii.dataobj)
    vox = float(np.prod(nii.header.get_zooms()[:3]))
    c = {k: int((seg == v).sum()) for k, v in {"NCR": 1, "ED": 2, "ET": 3}.items()}
    wt, tc = c["NCR"] + c["ED"] + c["ET"], c["NCR"] + c["ET"]
    volumes_ml = {
        "WT": round(wt * vox / 1000, 2),
        "TC": round(tc * vox / 1000, 2),
        "ET": round(c["ET"] * vox / 1000, 2),
        "NC": round(c["NCR"] * vox / 1000, 2),
        "ED": round(c["ED"] * vox / 1000, 2),
    }
    volumes_mm3 = {key: round(value * 1000, 2) for key, value in volumes_ml.items()}
    return {
        "case_id": case_id,
        "tumor_volume_mm3": volumes_mm3,
        "tumor_volume_mL": volumes_ml,
        "enhancement_ratio": round(c["ET"] / wt, 4) if wt else None,
        "necrosis_ratio": round(c["NCR"] / tc, 4) if tc else None,
        "edema_ratio": round(c["ED"] / wt, 4) if wt else None,
        "qc": {"has_tumor": wt > 0},
        "label_meaning": {"WT": "Whole Tumor", "TC": "Tumor Core", "ET": "Enhancing Tumor"},
    }

def extract_one(domain: str, label: str, case: str, **kw) -> dict:
    if domain == "brain":
        meta = _brain_volumetric(kw["seg"], case)
    elif domain == "cardiac":
        from hsm_unet.report.metrics import cardiac_metrics

        meta = cardiac_metrics.extract_cardiac_extended(kw["ed"], kw["es"], kw.get("info"))
        meta["case_id"] = case
    elif domain == "abdomen":
        from hsm_unet.report.metrics import abdomen_metrics

        meta = abdomen_metrics.extract_abdomen_extended(kw["seg"], image_path=kw.get("image"))
        meta["case_id"] = case
    else:
        raise ValueError(domain)
    meta["segmentation_source"] = label
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", required=True, choices=["brain", "cardiac", "abdomen"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--case", default="case")
    p.add_argument("--gt-seg")
    p.add_argument("--pred-seg")
    p.add_argument("--image", help="Optional original CT image for abdomen HU evidence")
    p.add_argument("--gt-ed")
    p.add_argument("--gt-es")
    p.add_argument("--pred-ed")
    p.add_argument("--pred-es")
    p.add_argument("--info", help="ACDC Info.cfg")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    sources = {}
    if a.domain == "cardiac":
        for label in ("gt", "pred"):
            ed, es = getattr(a, label + "_ed"), getattr(a, label + "_es")
            if bool(ed) != bool(es):
                p.error(f"--{label}-ed and --{label}-es must be supplied together")
            if ed and es:
                sources[label] = {"ed": ed, "es": es, "info": a.info}
    else:
        for label in ("gt", "pred"):
            seg = getattr(a, label + "_seg")
            if seg:
                sources[label] = {"seg": seg, "image": a.image}
    if not sources:
        p.error("Supply at least one segmentation source for the selected domain")
    out.mkdir(parents=True, exist_ok=True)
    for label, kwargs in sources.items():
        meta = extract_one(a.domain, label, a.case, **kwargs)
        decomp = ontology.get_ontology(a.domain).decompose(meta)
        (out / f"metadata_{label}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / f"findings_{label}.json").write_text(json.dumps(decomp, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
