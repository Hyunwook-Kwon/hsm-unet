#!/usr/bin/env python3
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np


def _iter_cases(split_dir: Path) -> list[tuple[Path, Path, str]]:
    tasks: list[tuple[Path, Path, str]] = []
    for patient_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for seg_path in sorted(patient_dir.glob("*_gt.nii.gz")):
            case_id = seg_path.name.replace("_gt.nii.gz", "")
            image_path = patient_dir / f"{case_id}.nii.gz"
            if not image_path.exists():
                continue
            tasks.append((image_path, seg_path, case_id))
    return tasks


def _process_one(args):
    image_path, seg_path, out_dir = args
    case_id = image_path.name.replace(".nii.gz", "")
    out_path = out_dir / f"{case_id}.npz"
    if out_path.exists():
        return case_id, "skip"

    try:
        from hsm_unet.data.preprocess import preprocess_acdc

        image, seg, _ = preprocess_acdc(image_path, seg_path)

        np.savez_compressed(out_path, image=image.astype(np.float32), mask=seg.astype(np.uint8))
        return case_id, f"ok {tuple(image.shape[1:])}"
    except Exception as exc:
        return case_id, f"ERROR: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ACDC NIfTI -> npz")
    parser.add_argument("--raw-root", default="data/raw/acdc", help="ACDC root directory.")
    parser.add_argument("--split", default="training", help="Subdirectory under raw-root.")
    parser.add_argument("--out-dir", default="data/preprocessed/acdc/train", help="Output npz directory.")
    parser.add_argument("--limit", type=int, default=0, help="Max labeled frames to process (0 = all).")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    split_dir = Path(args.raw_root) / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = _iter_cases(split_dir)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    print(f"[preprocess_acdc] {len(tasks)} labeled frames -> {out_dir}")
    if not tasks:
        print("[preprocess_acdc] No labeled frames found. Nothing to do.")
        return

    pool_tasks = [(image_path, seg_path, out_dir) for image_path, seg_path, _case_id in tasks]
    with mp.Pool(min(args.workers, len(pool_tasks))) as pool:
        for idx, (case_id, status) in enumerate(pool.imap_unordered(_process_one, pool_tasks), 1):
            print(f"  [{idx:>4}/{len(pool_tasks)}] {case_id}: {status}")

    print(f"[preprocess_acdc] Done. {len(list(out_dir.glob('*.npz')))} npz files in {out_dir}")


if __name__ == "__main__":
    main()
