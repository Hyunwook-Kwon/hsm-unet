#!/usr/bin/env python3
"""Evaluate a 2D HSM-UNet checkpoint on its configured patient partition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hsm_unet_2d.prediction import default_device, evaluate_checkpoint, read_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--no-postprocess", action="store_true")
    parser.add_argument("--ours-lcc", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep largest components for OURS posterior elements and sacrum (default: enabled)")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    settings = read_config(args.config)
    summary = evaluate_checkpoint(
        settings, checkpoint=args.checkpoint, root=args.data_root or Path(settings["data_root"]),
        split=args.split, output=args.output, prediction_dir=args.prediction_dir,
        postprocess=not args.no_postprocess, ours_lcc=args.ours_lcc, device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
