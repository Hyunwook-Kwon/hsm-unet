#!/usr/bin/env python3
"""Export native-coordinate 2D HSM-UNet masks without requiring labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from hsm_unet_2d.prediction import (
    checkpoint_runner, default_device, inference_paths, predict_paths, read_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-postprocess", action="store_true")
    parser.add_argument("--ours-lcc", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep largest components for OURS posterior elements and sacrum (default: enabled)")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    settings = read_config(args.config)
    runner = checkpoint_runner(settings, args.checkpoint, args.device)
    paths = inference_paths(settings["dataset"], args.input)
    predict_paths(runner, paths, postprocess=not args.no_postprocess, ours_lcc=args.ours_lcc,
                  prediction_dir=args.output, score=False)


if __name__ == "__main__":
    main()
