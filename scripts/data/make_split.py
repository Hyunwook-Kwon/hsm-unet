#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

import numpy as np


import hsm_unet.data.datasets  # noqa: F401
from hsm_unet.data.registry import get as _get_profile


def collect_case_items(data_dir: Path, raw: bool) -> list[tuple[str, Path]]:
    if raw:
        return sorted(((p.name, p) for p in data_dir.iterdir() if p.is_dir()), key=lambda x: x[0])
    npz_files = sorted(data_dir.rglob("*.npz"))
    return [(p.stem, p) for p in npz_files]


def has_et_label(case_path: Path, *, raw: bool, dataset_type: str) -> bool:
    if raw:
        profile = _get_profile(dataset_type)
        seg_path = case_path / f"{case_path.name}{profile.seg_suffix}.nii.gz"
        if not seg_path.exists():
            return False
        import nibabel as nib

        seg = np.asanyarray(nib.load(str(seg_path)).dataobj, dtype=np.int16)
        remapped = seg.copy()
        for src, dst in profile.label_remap.items():
            remapped[seg == src] = dst
        return bool((remapped == 3).any())

    with np.load(case_path) as data:
        if "mask" not in data:
            return False
        return bool((data["mask"] == 3).any())


def build_kfold_case_lists(
    case_ids: list[str],
    *,
    num_folds: int,
    seed: int,
    positive_case_ids: set[str] | None = None,
) -> list[dict[str, list[str]]]:
    if num_folds < 2:
        raise ValueError("num_folds must be >= 2 for k-fold generation.")
    if len(case_ids) < num_folds:
        raise ValueError(f"Need at least {num_folds} cases, got {len(case_ids)}.")

    rng = random.Random(seed)
    folds: list[list[str]] = [[] for _ in range(num_folds)]

    def _round_robin_assign(items: list[str]) -> None:
        rng.shuffle(items)
        for idx, case_id in enumerate(items):
            folds[idx % num_folds].append(case_id)

    if positive_case_ids:
        positive_ids = [case_id for case_id in case_ids if case_id in positive_case_ids]
        negative_ids = [case_id for case_id in case_ids if case_id not in positive_case_ids]
        _round_robin_assign(positive_ids)
        _round_robin_assign(negative_ids)
    else:
        items = list(case_ids)
        _round_robin_assign(items)

    split_payloads = []
    for fold_idx in range(num_folds):
        val_ids = list(folds[fold_idx])
        train_ids = [case_id for idx, fold in enumerate(folds) if idx != fold_idx for case_id in fold]
        split_payloads.append({"train": train_ids, "val": val_ids})
    return split_payloads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Root data directory")
    parser.add_argument("--dataset-type", default="brats_gli",
                        help="Dataset profile name recorded in the manifest.")
    parser.add_argument("--manifest-dir", required=True, help="Manifest output dir")
    parser.add_argument("--val-ratio", type=float, required=True)
    parser.add_argument("--test-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--raw", action="store_true", help="Scan for NIfTI case dirs instead of npz")
    parser.add_argument("--split-name", default=None,
                        help="Write all cases to a single named split (e.g. 'val') instead of splitting")
    parser.add_argument("--num-folds", type=int, default=1, help="Generate k-fold manifests when >1.")
    parser.add_argument(
        "--stratify-et",
        action="store_true",
        help="Balance ET-positive and ET-negative cases across folds.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest_dir = Path(args.manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    case_items = collect_case_items(data_dir, args.raw)
    case_ids = [case_id for case_id, _ in case_items]
    if not case_ids:
        raise FileNotFoundError(f"No cases found in {data_dir}")

    if args.split_name and args.num_folds > 1:
        raise ValueError("--split-name cannot be combined with --num-folds > 1.")
    if args.test_ratio > 0.0 and args.num_folds > 1:
        raise ValueError("--test-ratio is not supported when generating k-fold manifests.")

    if args.split_name:
        splits = {args.split_name: case_ids}
    elif args.num_folds > 1:
        positive_case_ids = None
        if args.stratify_et:
            positive_case_ids = {
                case_id
                for case_id, case_path in case_items
                if has_et_label(case_path, raw=args.raw, dataset_type=args.dataset_type)
            }
            print(
                f"[cv] ET-positive={len(positive_case_ids)} "
                f"ET-negative={len(case_ids) - len(positive_case_ids)}"
            )
        fold_splits = build_kfold_case_lists(
            case_ids,
            num_folds=args.num_folds,
            seed=args.seed,
            positive_case_ids=positive_case_ids,
        )
        for fold_idx, fold_split in enumerate(fold_splits):
            fold_dir = manifest_dir / f"fold{fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            for split_name, ids in fold_split.items():
                out_path = fold_dir / f"{split_name}.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "cases": ids,
                            "seed": args.seed,
                            "source": str(data_dir),
                            "dataset_type": args.dataset_type,
                            "num_folds": args.num_folds,
                            "fold": fold_idx,
                            "stratify_et": bool(args.stratify_et),
                        },
                        f,
                        indent=2,
                    )
                print(f"[fold{fold_idx}/{split_name}] {len(ids)} cases → {out_path}")
        return
    else:
        rng = random.Random(args.seed)
        rng.shuffle(case_ids)
        n = len(case_ids)
        n_test = int(n * args.test_ratio)
        n_val = int(n * args.val_ratio)
        n_train = n - n_val - n_test
        train = case_ids[:n_train]
        val = case_ids[n_train:n_train + n_val]
        test = case_ids[n_train + n_val:]
        splits = {"train": train, "val": val}
        if test:
            splits["test"] = test

    for split_name, ids in splits.items():
        out_path = manifest_dir / f"{split_name}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "cases": ids,
                    "seed": args.seed,
                    "source": str(data_dir),
                    "dataset_type": args.dataset_type,
                },
                f,
                indent=2,
            )
        print(f"[{split_name}] {len(ids)} cases → {out_path}")


if __name__ == "__main__":
    main()
