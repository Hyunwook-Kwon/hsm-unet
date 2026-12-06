# 3D volumetric training

The 3D model is `hsm_unet.models.HSMUNet`: a depthwise-separable 3D U-Net (encoder widths
16-32-64, bottleneck 128, GroupNorm + SiLU) with one HSM block (Hilbert serialization,
window-local Sinkhorn soft alignment, Mamba-2) before the bottleneck, one Mamba-2 block at
the bottleneck, and two auxiliary decoder heads for deep supervision.

## Data preparation

Raw datasets are not redistributed. Obtain them from their providers and keep them outside
version control (the default layout below lives under the git-ignored `data/`).

| Dataset | Input → output | Preprocessing | Split unit |
|---|---|---|---|
| BraTS-GLI (BraTS 2023 adult glioma) | 4 MRI channels → WT / TC / ET | LPS reorientation, per-channel z-score over nonzero voxels, label 4→3, crop to the brain bounding box | case |
| ACDC | 1 channel → RV / MYO / LV | LPS reorientation, 1–99 percentile clip, z-score; ED and ES frames only; whole volume kept and resized to 192×192×16 at load time | patient |

```bash
# BraTS-GLI: one folder per case (BraTS-GLI-XXXXX-XXX/ with -t1c, -t1n, -t2f, -t2w, -seg)
python scripts/data/preprocess_brats_gli.py --raw-root data/raw/brats2023_gli \
    --out-dir data/preprocessed/brats_gli
python scripts/data/make_split.py --data-dir data/preprocessed/brats_gli \
    --dataset-type brats_gli --manifest-dir data/manifests/brats_gli --val-ratio <ratio> --seed <seed>

# ACDC: data/raw/acdc/training/patientNNN/patientNNN_frameXX(_gt).nii.gz
python scripts/data/preprocess_acdc.py --raw-root data/raw/acdc --split training \
    --out-dir data/preprocessed/acdc/train
python scripts/data/make_split_acdc.py --data-dir data/preprocessed/acdc/train \
    --manifest-dir data/manifests/acdc --val-ratio <ratio> --seed <seed>
```

`make_split.py` splits every preprocessed case it finds. To train on a subset, write
`train.json` / `val.json` with the chosen case identifiers into the manifest directory instead.
The split ratio and seed are chosen by the user; `experiment.seed` in `configs/3d/_base.yaml`
(or `--seed`) sets the training seed.

Each `.npz` holds `image` (`C×H×W×D`, float32) and `mask` (`H×W×D`, uint8). A manifest
directory holds `train.json` and `val.json` with the case identifiers of each split.

## Training

```bash
python scripts/train_3d.py --config configs/3d/brats_gli.yaml
python scripts/train_3d.py --config configs/3d/acdc.yaml
```

`--root-base`, `--manifest-dir`, `--output-dir`, `--seed`, `--batch-size`, `--num-workers`
and `--resume auto|<checkpoint>` override the config. Training needs a CUDA device because
the Mamba-2 kernels of `mamba-ssm` are CUDA-only.

`configs/3d/_base.yaml` holds the defaults shared by both datasets; each dataset file sets
what differs.

| Setting | BraTS-GLI | ACDC |
|---|---|---|
| Input | 128³ crops, 50% foreground-centred | whole volume 192×192×16 |
| Pooling | isotropic | in-plane only in the first two stages |
| Sinkhorn window | 16 | 8 |
| Learning rate / weight decay | 2e-4 / 1e-5 | 5e-4 / 1e-4 |
| Batch × accumulation | 2 × 4 | 8 × 1 |
| Schedule | cosine annealing, 300 epochs | cosine warm restarts (period 30, 10 warm-up epochs), 1200 epochs |
| Loss | Dice + cross-entropy | Dice + cross-entropy with focal term and class weights |
| Validation | every epoch | every 5 epochs, threshold 0.3, flip TTA |
| Shared | AdamW, deep supervision (weight 0.4), gradient clipping 0.5, bfloat16 autocast | |

Augmentation: random flips, 90-degree rotations, scaling, gamma, intensity scaling, contrast,
Gaussian noise and blur; BraTS-GLI additionally uses elastic deformation and intensity shifts.

Validation runs inside the training loop on the validation manifest and selects
`best_model.pt` by mean region Dice.

## Outputs

`<output_dir>/checkpoints/` (`best_model.pt`, `last_state.pt`, per-improvement snapshots),
`<output_dir>/logs/`, and the resolved configuration (`config_resolved.yaml`,
`resolved_config.json`, `run_info.json`). No trained weights are distributed with this
repository. Evaluation and inference on raw volumes are described in
[3D evaluation and inference](3d_evaluation.md).
