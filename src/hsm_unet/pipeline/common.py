from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Tuple

import numpy as np
from torch.utils.data import Subset


def parse_target_size(value: str) -> Tuple[int, int, int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError("target_size must be 'H,W,D' (e.g., 128,128,64).")
    return tuple(int(p) for p in parts)


def check_divisible_by_8(size: Tuple[int, int, int]) -> None:
    h, w, d = size
    if h % 8 != 0 or w % 8 != 0 or d % 8 != 0:
        raise ValueError("H/W/D must be divisible by 8 for HSM_UNet pooling.")


def random_subset(dataset, ratio: float, seed: int):
    if ratio >= 1.0:
        return dataset
    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)
    subset_size = max(1, int(len(dataset) * ratio))
    return Subset(dataset, indices[:subset_size])


def case_ids_from_manifest(manifest_path: Path) -> list[str] | None:
    if not manifest_path.exists():
        return None
    with open(manifest_path, "r") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict) and "cases" in data:
        return [str(x) for x in data["cases"]]
    raise ValueError(f"Unrecognised manifest format in {manifest_path}")


def case_ids_from_preprocessed(val_root: Path):
    if not val_root.exists():
        return None
    npz_files = sorted(val_root.glob("*.npz"))
    if not npz_files:
        return None
    return [p.stem for p in npz_files]


def resolve_case_ids(
    manifest_dir: str | Path | None,
    split: str,
    preprocessed_root: Path | None = None,
) -> list[str] | None:
    if manifest_dir is not None:
        manifest_path = Path(manifest_dir) / f"{split}.json"
        ids = case_ids_from_manifest(manifest_path)
        if ids is not None:
            return ids
    if preprocessed_root is not None:
        ids = case_ids_from_preprocessed(preprocessed_root / split)
        if ids is not None:
            return ids
        return case_ids_from_preprocessed(preprocessed_root)
    return None


def parse_epoch_from_name(path: Path):
    match = re.search(r"epoch(\d+)", path.name)
    return int(match.group(1)) if match else None


def find_latest_epoch_checkpoint(ckpt_dir: Path):
    candidates = list(ckpt_dir.glob("epoch*_dice*.pt"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: (parse_epoch_from_name(p) or -1, p.stat().st_mtime))
    return candidates[-1]


def scan_best_dice(ckpt_dir: Path):
    best_dice = None
    for path in ckpt_dir.glob("epoch*_dice*.pt"):
        match = re.search(r"dice([0-9.]+)", path.name)
        if not match:
            continue
        dice = float(match.group(1))
        if best_dice is None or dice > best_dice:
            best_dice = dice
    return best_dice


def resolve_resume_checkpoint(repo_root: Path, resume: str, exp_dir: Path):
    if not resume:
        return None
    ckpt_dir = exp_dir / "checkpoints"
    if resume.lower() == "auto":
        last_state = ckpt_dir / "last_state.pt"
        if last_state.exists():
            return last_state
        return find_latest_epoch_checkpoint(ckpt_dir)
    candidate = Path(resume)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    rel_root = repo_root / candidate
    if rel_root.exists():
        return rel_root
    rel_ckpt = ckpt_dir / candidate
    if rel_ckpt.exists():
        return rel_ckpt
    return None


def set_cosine_lr(optimizer, base_lr: float, eta_min: float, t_max: int, epoch: int):
    t_cur = max(0, epoch)
    lr = eta_min + (base_lr - eta_min) * (1 + math.cos(math.pi * t_cur / t_max)) / 2.0
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def _dev_shm_size_gb() -> float | None:
    shm_path = Path("/dev/shm")
    if not shm_path.exists():
        return None
    try:
        stat = os.statvfs(str(shm_path))
    except OSError:
        return None
    if stat.f_frsize <= 0 or stat.f_blocks <= 0:
        return None
    return (stat.f_frsize * stat.f_blocks) / (1024**3)


def resolve_num_workers(requested: int) -> tuple[int, str | None]:
    if requested <= 0:
        return requested, None
    allow_small = str(os.environ.get("MAMBA3D_ALLOW_SMALL_SHM", "")).strip().lower() in {
        "1", "true", "yes",
    }
    if allow_small:
        return requested, None
    min_gb_raw = os.environ.get("MAMBA3D_SHM_MIN_GB", "1.0")
    try:
        min_gb = float(min_gb_raw)
    except ValueError:
        min_gb = 1.0
    shm_gb = _dev_shm_size_gb()
    if shm_gb is None:
        return requested, None
    if shm_gb < min_gb:
        msg = (
            f"[DataLoader] /dev/shm={shm_gb:.2f} GB < {min_gb:.2f} GB; "
            "forcing num_workers=0 to avoid shared-memory bus errors. "
            "Increase container --shm-size or set MAMBA3D_ALLOW_SMALL_SHM=1 to override."
        )
        return 0, msg
    return requested, None
