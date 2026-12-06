from __future__ import annotations

from pathlib import Path
from typing import Any

import hsm_unet.data.datasets  # noqa: F401
from hsm_unet.data.registry import get as _get_profile
from hsm_unet.pipeline.common import resolve_case_ids

_DEFAULT_NPZ_ROOT = "data/preprocessed"
_DEFAULT_RAW_ROOT = "data/raw"


def _coerce_size(raw):
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return tuple(int(v) for v in raw)
    return raw


def _has_raw_cases(raw_root: str, split: str, dataset_type: str) -> bool:
    base = Path(raw_root) / split
    if not base.exists():
        return False
    profile = _get_profile(dataset_type)
    return any(p.is_dir() and p.name.startswith(profile.case_id_prefix) for p in base.iterdir())


def _has_manifest(manifest_dir: str | Path | None, split: str) -> bool:
    if manifest_dir is None:
        return False
    return (Path(manifest_dir) / f"{split}.json").exists()


def _resolve_npz_root(root_base: str | Path, split: str) -> Path:
    base = Path(root_base)
    split_dir = base / split
    if split_dir.exists() and any(split_dir.glob("*.npz")):
        return split_dir
    if base.exists() and any(base.glob("*.npz")):
        return base
    return split_dir


def _resolve_backend(data_cfg: dict[str, Any], split: str) -> str:
    backend = str(data_cfg.get("backend", "auto")).strip().lower()
    if backend in {"raw", "npz"}:
        return backend

    npz_root = str(data_cfg.get("root_base", _DEFAULT_NPZ_ROOT))
    npz_dir = _resolve_npz_root(npz_root, split)
    if npz_dir.exists() and any(npz_dir.glob("*.npz")):
        return "npz"

    raw_root = str(data_cfg.get("raw_root", _DEFAULT_RAW_ROOT))
    raw_split = str(data_cfg.get("raw_split", "train")) if split == "train" else str(
        data_cfg.get("val_raw_split", data_cfg.get("raw_split", "train"))
    )
    dataset_type = str(data_cfg.get("dataset_type", "brats_gli")).strip().lower()
    if _has_raw_cases(raw_root, raw_split, dataset_type=dataset_type):
        return "raw"
    return "npz"


def _build_train_ds(
    data_cfg: dict,
    root_base: str,
    target_size,
    crop_size,
    use_dist_map: bool,
    aug_cfg: dict,
    use_aug: bool,
    fg_prob: float,
    manifest_dir,
    dataset_type: str,
):
    profile = _get_profile(dataset_type)
    sampling_cfg = data_cfg.get("sampling", {}) if isinstance(data_cfg.get("sampling", {}), dict) else {}
    label_probabilities = sampling_cfg.get("label_probabilities")
    npz_root = _resolve_npz_root(root_base, "train")
    case_ids = resolve_case_ids(manifest_dir, "train", Path(root_base))

    if _resolve_backend(data_cfg, split="train") == "raw":
        from hsm_unet.data.common.dataset import BraTSRawPatchDataset

        return BraTSRawPatchDataset(
            raw_root=data_cfg.get("raw_root", _DEFAULT_RAW_ROOT),
            split_dir=data_cfg.get("raw_split", "train"),
            case_ids=case_ids,
            crop_size=_coerce_size(crop_size),
            target_size=_coerce_size(target_size) if not crop_size else None,
            random_crop=True,
            foreground_prob=fg_prob,
            normalize=True,
            return_dist_map=use_dist_map,
            augment=use_aug,
            augment_cfg=aug_cfg,
            profile_name=profile.name,
        )
    from hsm_unet.data.common.dataset import BraTSTrainDataset

    return BraTSTrainDataset(
        root_dir=str(npz_root),
        target_size=_coerce_size(target_size) if not crop_size else None,
        crop_size=_coerce_size(crop_size),
        random_crop=True,
        foreground_prob=fg_prob,
        label_probabilities=label_probabilities,
        return_dist_map=use_dist_map,
        augment=use_aug,
        augment_cfg=aug_cfg,
        case_ids=case_ids,
        profile_name=profile.name,
    )


def _build_val_ds(
    data_cfg: dict,
    val_cfg: dict,
    root_base: str,
    target_size,
    crop_size,
    use_dist_map: bool,
    fg_prob: float,
    manifest_dir,
    dataset_type: str,
):
    profile = _get_profile(dataset_type)
    if _has_manifest(manifest_dir, "val"):
        val_npz_root = _resolve_npz_root(root_base, "train")
    else:
        val_npz_root = _resolve_npz_root(root_base, "val")

    val_backend_cfg = str(val_cfg.get("backend", "")).strip().lower()
    if val_backend_cfg in {"raw", "npz"}:
        val_backend = val_backend_cfg
    elif "use_raw" in val_cfg:
        val_backend = "raw" if bool(val_cfg.get("use_raw", False)) else "npz"
    else:
        val_backend = _resolve_backend(data_cfg, split="val")

    case_ids = resolve_case_ids(manifest_dir, "val", Path(root_base))
    if val_backend == "raw":
        from hsm_unet.data.common.dataset import BraTSRawVolumeDataset

        raw_root = val_cfg.get("raw_root", data_cfg.get("raw_root", _DEFAULT_RAW_ROOT))
        raw_split = val_cfg.get("raw_split", data_cfg.get("val_raw_split", data_cfg.get("raw_split", "train")))
        return BraTSRawVolumeDataset(
            raw_root=raw_root,
            split_dir=raw_split,
            case_ids=case_ids,
            target_size=_coerce_size(target_size) if not crop_size else None,
            normalize=True,
            profile_name=profile.name,
        )
    from hsm_unet.data.common.dataset import BraTSTrainDataset

    return BraTSTrainDataset(
        root_dir=str(val_npz_root),
        target_size=_coerce_size(target_size) if not crop_size else None,
        crop_size=_coerce_size(crop_size),
        random_crop=False,
        center_crop=True,
        foreground_prob=fg_prob,
        return_dist_map=use_dist_map,
        case_ids=case_ids,
        profile_name=profile.name,
    )


def build_train_val_datasets(
    cfg: dict[str, Any],
    root_base: str,
    target_size,
    train_crop_size,
    val_crop_size,
    use_dist_map: bool,
):
    data_cfg = cfg.get("data", {})
    val_cfg = cfg.get("validation", {})
    dataset_type = str(data_cfg.get("dataset_type", "brats_gli")).strip().lower()

    aug_cfg = data_cfg.get("augmentation", {})
    use_aug = bool(aug_cfg.get("enabled", False))
    fg_prob = float(data_cfg.get("foreground_prob", 0.0))
    manifest_dir = data_cfg.get("manifest_dir", None)

    train_ds = _build_train_ds(
        data_cfg, root_base, target_size, train_crop_size, use_dist_map,
        aug_cfg, use_aug, fg_prob, manifest_dir, dataset_type,
    )
    val_ds = _build_val_ds(
        data_cfg, val_cfg, root_base, target_size, val_crop_size,
        use_dist_map, fg_prob, manifest_dir, dataset_type,
    )
    return train_ds, val_ds
