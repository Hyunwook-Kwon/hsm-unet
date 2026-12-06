#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def patient_id_from_case(case_id: str) -> str:
    return case_id.split("_")[0]


def collect_case_ids(data_dir: Path) -> list[str]:
    return sorted(path.stem for path in data_dir.glob("*.npz"))


def build_patient_level_splits(
    case_ids: list[str],
    *,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for case_id in case_ids:
        grouped.setdefault(patient_id_from_case(case_id), []).append(case_id)

    patient_ids = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    n_patients = len(patient_ids)
    n_test = int(n_patients * test_ratio)
    n_val = int(n_patients * val_ratio)
    n_train = n_patients - n_val - n_test

    train_patients = patient_ids[:n_train]
    val_patients = patient_ids[n_train:n_train + n_val]
    test_patients = patient_ids[n_train + n_val:]

    def _expand(patient_subset: list[str]) -> list[str]:
        expanded: list[str] = []
        for patient_id in patient_subset:
            expanded.extend(sorted(grouped[patient_id]))
        return expanded

    splits = {
        "train": _expand(train_patients),
        "val": _expand(val_patients),
    }
    if test_patients:
        splits["test"] = _expand(test_patients)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Make patient-level ACDC split manifests.")
    parser.add_argument(
        "--data-dir",
        default="data/preprocessed/acdc/train",
        help="Directory containing preprocessed ACDC .npz files.",
    )
    parser.add_argument(
        "--manifest-dir",
        default="data/manifests/acdc",
        help="Output manifest directory.",
    )
    parser.add_argument("--val-ratio", type=float, required=True)
    parser.add_argument("--test-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest_dir = Path(args.manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    case_ids = collect_case_ids(data_dir)
    if not case_ids:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")

    splits = build_patient_level_splits(
        case_ids,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    for split_name, split_case_ids in splits.items():
        out_path = manifest_dir / f"{split_name}.json"
        payload = {
            "cases": split_case_ids,
            "seed": args.seed,
            "source": str(data_dir),
            "dataset_type": "acdc",
            "group_by_patient": True,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[{split_name}] {len(split_case_ids)} cases → {out_path}")


if __name__ == "__main__":
    main()
