from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from hsm_unet.config import load_resolved_config
from hsm_unet.data.registry import get
from hsm_unet.evaluation.metrics import binary_metrics, summarize
from hsm_unet.pipeline.infer import discover_cases, infer_case, load_model, prediction_path


def evaluate(model, cases: list[dict], cfg: dict, device: torch.device, output: str | Path, save_predictions=False) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    profile = get(cfg["data"]["dataset_type"])
    per_case = []
    flat = []
    for case in cases:
        if not case["reference"].exists():
            raise FileNotFoundError(f"Reference mask missing: {case['reference']}")
        prediction = infer_case(model, case, cfg, device)
        reference = nib.load(str(case["reference"]))
        if prediction.shape != reference.shape or not np.allclose(prediction.affine, reference.affine, rtol=0, atol=1e-5):
            raise ValueError(f"Reference image grid mismatch: {case['case_id']}")
        if save_predictions:
            nib.save(prediction, str(prediction_path(output, case["case_id"])))
        pred = np.asanyarray(prediction.dataobj).astype(np.uint8)
        ref = np.asanyarray(reference.dataobj).astype(np.uint8)
        if profile.name == "brats_gli":
            pred[pred == 4] = 3
            ref[ref == 4] = 3
        pred_regions = profile.seg_to_regions(pred)
        ref_regions = profile.seg_to_regions(ref)
        spacing = tuple(float(v) for v in prediction.header.get_zooms()[:3])
        regions = {}
        for index, name in enumerate(profile.region_names):
            metric = binary_metrics(pred_regions[index], ref_regions[index], spacing)
            regions[name] = metric
            flat.append({"case_id": case["case_id"], "region": name, **metric})
        per_case.append({"case_id": case["case_id"], "spacing_mm": spacing, "regions": regions})
    summary = {
        "dataset_type": profile.name,
        "case_count": len(per_case),
        "inference": cfg["inference"],
        "dice_convention": "Both empty is 1; exactly one empty is 0.",
        "hd95_convention": "Symmetric pooled surface-distance 95th percentile in millimetres, with 6-connected surfaces. Undefined if either structure is empty; JSON null. Means use defined cases only, with undefined counts and reasons reported.",
        "regions": summarize(per_case, profile.region_names),
    }
    (output / "per_case.json").write_text(json.dumps(per_case, indent=2, allow_nan=False) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (output / "per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "region", "dice", "hd95_mm", "hd95_status"])
        writer.writeheader()
        writer.writerows(flat)
    with (output / "mean.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["region", "dice_mean", "hd95_mm_mean", "hd95_defined", "hd95_undefined"])
        writer.writeheader()
        for name, row in summary["regions"].items():
            writer.writerow({"region": name, **{key: value for key, value in row.items() if key != "hd95_status_counts"}})
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Native-grid 3D Dice and physical HD95 evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--device")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_resolved_config(args.config)
    device = torch.device(args.device or cfg.get("device", "cuda"))
    model = load_model(cfg, args.checkpoint, device)
    cases = discover_cases(args.raw_root, cfg["data"]["dataset_type"], args.cases)
    summary = evaluate(model, cases, cfg, device, args.output, args.save_predictions)
    print(json.dumps(summary, indent=2, allow_nan=False))
