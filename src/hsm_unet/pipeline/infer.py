from __future__ import annotations

import argparse
from importlib import import_module
from itertools import combinations, product
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from hsm_unet.config import load_resolved_config
from hsm_unet.data.preprocess import preprocess_acdc, preprocess_brats, restore_label
from hsm_unet.data.registry import get
from hsm_unet.evaluation.postprocess import regions_to_label


def load_case_ids(path: str | Path) -> list[str]:
    path = Path(path)
    payload = json.loads(path.read_text())
    entries = payload.get("cases", []) if isinstance(payload, dict) else payload
    return list(dict.fromkeys(str(item.get("case_id", item.get("cid"))) if isinstance(item, dict) else str(item) for item in entries))


def discover_cases(root: str | Path, dataset_type: str, cases: str | Path | None = None) -> list[dict]:
    root = Path(root)
    rows = []
    if dataset_type == "brats_gli":
        dirs = [root] if (root / f"{root.name}-t1c.nii.gz").exists() else sorted({p.parent for p in root.rglob("*-t1c.nii.gz")})
        rows = [{"case_id": p.name, "image": p, "reference": p / f"{p.name}-seg.nii.gz"} for p in dirs]
    elif dataset_type == "acdc":
        paths = [root] if root.is_file() else sorted(root.rglob("*_frame*.nii.gz"))
        rows = [{"case_id": p.name.removesuffix(".nii.gz"), "image": p, "reference": p.with_name(p.name.replace(".nii.gz", "_gt.nii.gz"))} for p in paths if not p.name.endswith("_gt.nii.gz") and "_4d" not in p.name]
    else:
        raise ValueError(f"Unsupported dataset_type: {dataset_type}")
    if cases is not None:
        requested = load_case_ids(cases)
        selected = set(requested)
        rows = [row for row in rows if row["case_id"] in selected or (dataset_type == "acdc" and row["case_id"].split("_frame")[0] in selected)]
        found = {row["case_id"] for row in rows}
        if dataset_type == "acdc":
            found.update(cid.split("_frame")[0] for cid in list(found))
        missing = selected - found
        if missing:
            raise FileNotFoundError(f"Requested cases not found: {sorted(missing)}")
    if not rows:
        raise FileNotFoundError(f"No {dataset_type} cases found under {root}")
    return rows


def load_model(cfg: dict, checkpoint: str | Path, device: torch.device) -> torch.nn.Module:
    build = import_module("hsm_unet.pipeline.model_factory").build_hsm_unet
    model = build(cfg["model"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = cfg["inference"]["weights"]
    if weights not in {"auto", "model", "ema"}:
        raise ValueError("inference.weights must be auto, model or ema")
    if "model" in state:
        use_ema = weights == "ema" or (weights == "auto" and bool(state.get("cfg", cfg).get("ema", {}).get("use_for_eval", True)) and "ema" in state)
        state = state["ema" if use_ema else "model"]
    elif weights == "ema":
        raise ValueError("EMA selection requires a training-state checkpoint containing ema")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _starts(length: int, patch: int, overlap: float) -> list[int]:
    starts = list(range(0, length - patch + 1, max(1, int(patch * (1 - overlap)))))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def predict_logits(model, image: torch.Tensor, cfg: dict, device: torch.device) -> torch.Tensor:
    protocol = cfg["inference"]
    sw = protocol["sliding_window"]
    overlap = float(sw["overlap"])
    if not 0 <= overlap < 1:
        raise ValueError("inference.sliding_window.overlap must be in [0, 1)")
    patch = tuple(int(v) for v in sw["patch_size"]) if sw["enabled"] else tuple(image.shape[-3:])
    original_shape = tuple(image.shape[-3:])
    padding = [max(0, p - n) for p, n in zip(patch, original_shape)]
    if any(padding):
        image = F.pad(image, tuple(v for pad in reversed(padding) for v in (0, pad)))
    shape = tuple(image.shape[-3:])
    axes = tuple(int(a) + 2 for a in protocol["tta"]["axes"])
    if any(a not in {2, 3, 4} for a in axes) or len(set(axes)) != len(axes):
        raise ValueError("inference.tta.axes must be distinct spatial axes from 0, 1, 2")
    flips = [()] + [choice for n in range(1, len(axes) + 1) for choice in combinations(axes, n)] if protocol["tta"]["enabled"] else [()]
    amp = cfg.get("amp", {})
    dtype = torch.bfloat16 if amp.get("dtype", "bfloat16") in {"bf16", "bfloat16"} else torch.float16
    out = torch.zeros((1, cfg["model"]["out_channels"], *shape), dtype=torch.float32)
    count = torch.zeros(shape, dtype=torch.float32)
    use_domain = cfg["model"].get("use_dataset_aware_head", False) or cfg["model"].get("use_domain_token", False)
    domain = torch.tensor([get(cfg["data"]["dataset_type"]).domain_id], device=device) if use_domain else None
    for start in product(*[_starts(n, p, overlap) for n, p in zip(shape, patch)]):
        slices = tuple(slice(s, s + p) for s, p in zip(start, patch))
        tile = image[(slice(None), slice(None), *slices)].to(device)
        accumulated = None
        for flip in flips:
            aug = tile.flip(flip) if flip else tile
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda" and amp.get("enabled", True)):
                result = model(aug, **({"domain_id": domain} if use_domain else {}))
            logits = result[0] if isinstance(result, tuple) else result
            logits = logits.flip(flip) if flip else logits
            if accumulated is None:
                accumulated = logits.float()
            else:
                accumulated.add_(logits.float())
        accumulated.div_(len(flips))
        out[(slice(None), slice(None), *slices)] += accumulated.cpu()
        count[slices] += 1
    out.div_(count)
    return out[(slice(None), slice(None), *(slice(0, n) for n in original_shape))]


@torch.inference_mode()
def infer_case(model, case: dict, cfg: dict, device: torch.device) -> nib.Nifti1Image:
    dataset_type = cfg["data"]["dataset_type"]
    if dataset_type == "brats_gli":
        image, _, geometry = preprocess_brats(case["image"])
        convention = cfg["inference"]["enhancing_label"]
        if convention != "auto":
            geometry.enhancing_label = int(convention)
        if geometry.enhancing_label not in {3, 4}:
            raise ValueError("inference.enhancing_label must be auto, 3 or 4")
    elif dataset_type == "acdc":
        image, _, geometry = preprocess_acdc(case["image"], target_size=cfg["data"]["target_size"])
    else:
        raise ValueError(f"Unsupported dataset_type: {dataset_type}")
    tensor = torch.from_numpy(np.ascontiguousarray(image))[None]
    probs = predict_logits(model, tensor, cfg, device).sigmoid()[0].numpy()
    label = regions_to_label(probs, get(dataset_type), cfg["inference"]["thresholds"], cfg["inference"]["largest_component"])
    return restore_label(label, geometry)


def prediction_path(output: str | Path, case_id: str) -> Path:
    return Path(output) / f"{case_id}_pred.nii.gz"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Native-grid 3D HSM-UNet inference")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases")
    parser.add_argument("--device")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_resolved_config(args.config)
    device = torch.device(args.device or cfg.get("device", "cuda"))
    model = load_model(cfg, args.checkpoint, device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for case in discover_cases(args.input, cfg["data"]["dataset_type"], args.cases):
        path = prediction_path(output, case["case_id"])
        nib.save(infer_case(model, case, cfg, device), str(path))
        print(path)
