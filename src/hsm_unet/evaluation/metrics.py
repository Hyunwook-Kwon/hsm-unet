from __future__ import annotations

import numpy as np
from scipy import ndimage


def binary_metrics(prediction: np.ndarray, reference: np.ndarray, spacing) -> dict:
    prediction = prediction.astype(bool, copy=False)
    reference = reference.astype(bool, copy=False)
    pred_count = int(prediction.sum())
    ref_count = int(reference.sum())
    total = pred_count + ref_count
    dice = float(2 * np.count_nonzero(prediction & reference) / total) if total else 1.0
    if not pred_count or not ref_count:
        status = "both_empty" if not total else "prediction_empty" if not pred_count else "reference_empty"
        return {"dice": dice, "hd95_mm": None, "hd95_status": status}
    structure = ndimage.generate_binary_structure(3, 1)
    pred_surface = prediction ^ ndimage.binary_erosion(prediction, structure=structure, border_value=0)
    ref_surface = reference ^ ndimage.binary_erosion(reference, structure=structure, border_value=0)
    to_ref = ndimage.distance_transform_edt(~ref_surface, sampling=spacing)[pred_surface]
    to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)[ref_surface]
    hd95 = float(np.percentile(np.concatenate((to_ref, to_pred)), 95))
    return {"dice": dice, "hd95_mm": hd95, "hd95_status": "defined"}


def summarize(per_case: list[dict], region_names: list[str]) -> dict:
    summary = {}
    for name in region_names:
        rows = [case["regions"][name] for case in per_case]
        defined = [row["hd95_mm"] for row in rows if row["hd95_mm"] is not None]
        summary[name] = {
            "dice_mean": float(np.mean([row["dice"] for row in rows])),
            "hd95_mm_mean": float(np.mean(defined)) if defined else None,
            "hd95_defined": len(defined),
            "hd95_undefined": len(rows) - len(defined),
            "hd95_status_counts": {status: sum(row["hd95_status"] == status for row in rows) for status in ("defined", "both_empty", "prediction_empty", "reference_empty")},
        }
    return summary
