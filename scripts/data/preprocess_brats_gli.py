#!/usr/bin/env python3
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np


def load_case_ids(path: str | Path) -> list[str]:
    case_path = Path(path)
    if not case_path.exists():
        raise FileNotFoundError(f"Case list not found: {case_path}")

    if case_path.suffix.lower() == ".json":
        payload = json.loads(case_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [str(item) for item in payload]
        if isinstance(payload, dict) and "cases" in payload:
            return [str(item) for item in payload["cases"]]
        raise ValueError(f"Unsupported case-list JSON format: {case_path}")

    return [
        line.strip()
        for line in case_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _process_one(args):
    case_dir, out_dir = args
    from hsm_unet.data.preprocess import preprocess_brats

    case_id = case_dir.name
    out_path = out_dir / f"{case_id}.npz"
    if out_path.exists():
        return case_id, "skip"
    try:
        image, mask, _ = preprocess_brats(case_dir)
        np.savez_compressed(out_path, image=image.astype(np.float32), mask=mask.astype(np.uint8))
        return case_id, f"ok {image.shape[1:]}"
    except Exception as e:
        return case_id, f"ERROR: {e}"


def main():
    parser = argparse.ArgumentParser(description="Preprocess raw BraTS-GLI NIfTI -> npz")
    parser.add_argument("--raw-root", required=True,
                        help="Directory containing one BraTS-GLI-XXXXX-XXX folder per case.")
    parser.add_argument("--out-dir", required=True, help="Output directory for .npz files.")
    parser.add_argument(
        "--case-list",
        default=None,
        help="Optional JSON/plain-text case list used to restrict preprocessing.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max cases to process (0 = all)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    raw_dir = Path(args.raw_root)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data not found: {raw_dir}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    if args.case_list:
        requested_case_ids = list(dict.fromkeys(load_case_ids(args.case_list)))
        case_lookup = {case_dir.name: case_dir for case_dir in cases}
        missing_case_ids = [case_id for case_id in requested_case_ids if case_id not in case_lookup]
        if missing_case_ids:
            preview = ", ".join(missing_case_ids[:5])
            suffix = " ..." if len(missing_case_ids) > 5 else ""
            print(
                f"[preprocess] Warning: {len(missing_case_ids)} case IDs from "
                f"{args.case_list} were not found under {raw_dir}: {preview}{suffix}"
            )
        cases = [case_lookup[case_id] for case_id in requested_case_ids if case_id in case_lookup]
    if args.limit > 0:
        cases = cases[: args.limit]

    print(f"[preprocess] brats_gli: {len(cases)} cases → {out_dir}")

    tasks = [(c, out_dir) for c in cases]
    if not tasks:
        print("[preprocess] No cases selected. Nothing to do.")
        return
    with mp.Pool(min(args.workers, len(tasks))) as pool:
        for i, (case_id, status) in enumerate(pool.imap_unordered(_process_one, tasks), 1):
            print(f"  [{i:>4}/{len(tasks)}] {case_id}: {status}")

    done = len(list(out_dir.glob("*.npz")))
    print(f"\n[preprocess] Done. {done} .npz files in {out_dir}")


if __name__ == "__main__":
    main()
