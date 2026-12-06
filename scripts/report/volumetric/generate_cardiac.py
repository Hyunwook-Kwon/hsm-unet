"""Generate cardiac reports from reference or predicted ACDC ED/ES masks."""
from __future__ import annotations

import argparse
from pathlib import Path

from hsm_unet.report.metrics import cardiac_metrics as cm
from common import add_generation_arguments, write_case


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--acdc-root", required=True, help="Root containing patientNNN/Info.cfg and reference masks")
    p.add_argument("--pred-dir", help="Root containing patientNNN_frameNN_pred.nii.gz")
    p.add_argument("--only", default="", help="Optional comma-separated patient IDs")
    add_generation_arguments(p)
    a = p.parse_args(argv)
    if a.mask_source == "predicted" and not a.pred_dir:
        p.error("--pred-dir is required for predicted masks")
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    for pdir in sorted(Path(a.acdc_root).glob("patient*")):
        if not pdir.is_dir() or (only and pdir.name not in only):
            continue
        pat = pdir.name
        info_path = pdir / "Info.cfg"
        info = cm.parse_acdc_info(info_path)
        ed_n, es_n = int(info["ED"]), int(info["ES"])
        if a.mask_source == "reference":
            ed = pdir / f"{pat}_frame{ed_n:02d}_gt.nii.gz"
            es = pdir / f"{pat}_frame{es_n:02d}_gt.nii.gz"
        else:
            ed = Path(a.pred_dir) / f"{pat}_frame{ed_n:02d}_pred.nii.gz"
            es = Path(a.pred_dir) / f"{pat}_frame{es_n:02d}_pred.nii.gz"
        meta = cm.extract_cardiac_extended(str(ed), str(es), str(info_path))
        meta["case_id"] = pat
        if a.mask_source == "predicted":
            meta["metadata_source"] = "hsm_unet_pred_mask"
        write_case(a, "cardiac", pat, meta)


if __name__ == "__main__":
    main()
