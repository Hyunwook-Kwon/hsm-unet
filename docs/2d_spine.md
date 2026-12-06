# 2D spine training

The training package contains `HSMUNetBHI2D`, the depth-three 2D HSM-UNet,
with base width 16 and auxiliary supervision at half and quarter resolution.
Unlike the volumetric model, it uses 2D depthwise-separable convolutions,
bilinear upsampling, and a true 2D Hilbert index. It processes sagittal slices
independently; the alignment, Mamba-2, adjoint projection, and gated residual
operations remain sequence operations.

## Raw data

OURS (AISSLab sagittal lumbar-spine MRI, internal key `aiss_sagittal`):

```text
data/ours/
  Segmentation/
    Middle_Slice/<patient>_<slice>.png
    Masks/<patient>_<slice>M.png
  DICOM/<patient>/                 # optional patient-ID directories only
```

The mask stem is exactly the image stem plus `M`. PNGs are read as grayscale;
image intensities are divided by 255. Stored mask intensities
`0, 50, 100, 150, 200, 255` map to classes `0..5`: background, posterior
element A, posterior element B, vertebral body, intervertebral disc, sacrum.
No resizing or random augmentation is applied. Pixel spacing defaults to 1 mm;
PNG validation distances therefore do not recover acquisition-specific spacing.

Patient IDs are the filename prefix before the first underscore. Sorted unique
patient IDs are shuffled using the configured split seed, then assigned using
the configured train/validation/test fractions with rounded group counts.
If `DICOM/` exists, its directory names provide the patient inventory; no DICOM
images are loaded. Otherwise paired PNG filenames provide that inventory.
Cases remain sorted within each partition, without case limits. Training and
evaluation share this partition code. The test partition is not used in training.

SPIDER:

```text
data/spider/
  downloads/overview.csv
  extracted/images/images/<patient>_<modality>.mha
  extracted/masks/masks/<patient>_<modality>.mha
```

`overview.csv` needs `new_file_name` and `subset` columns. All patients marked
`training` enter training; the remaining official patients enter validation.
All modalities are eligible. Each epoch deterministically samples training
series to match validation proportions of ASL orientation and T2-SPACE modality,
using the configured sampling seed; no validation patient enters that pool.
Rare strata may be sampled with replacement. The official validation partition
is used for validation; SPIDER has no separate test partition in this package.

MetaImage files must be 3D with a little-endian `ElementDataFile = LOCAL`
payload (optionally zlib compressed). Image and mask shape, spacing, and physical
affine must agree. LPS metadata are converted to RAS. The unique thickest spacing
axis becomes slice depth; direction cosines determine the in-plane permutation.
Reorientation permutes voxels without interpolation or resampling, including
ASL and RAI acquisition conventions. Raw image intensities are retained.
Instance labels 1–25 and 101–125 collapse to vertebra (1), 100 to spinal canal
(2), and 201–225 to disc (3); all remaining values become background (0).
The optional disk cache stores float16 images and int16 targets; subsequent
reads convert these to float32/int64.

## Train

From the repository root after installing its dependencies:

```bash
python scripts/train_2d.py --config configs/2d/ours.yaml --data-root data/ours --output outputs/2d/ours --device cuda
python scripts/train_2d.py --config configs/2d/spider.yaml --data-root data/spider --output outputs/2d/spider --device cuda
```

PyTorch, NumPy, SciPy, Pillow, PyYAML, and a compatible CUDA `mamba-ssm`
installation are required. The configs describe the fixed loss and HSM settings.
Training uses AdamW, cosine warm restarts, sequential within-case slice batches,
and CUDA BF16 autocast. Validation reconstructs native slice order and uses
foreground mean Dice to select `best.pt`; SPIDER validation also removes tiny
volume components and isolated slice components. Patience is measured in elapsed
epochs since the best validation checkpoint, not in validation events.

## Outputs

Each output directory contains `last.pt`, `best.pt`, `checkpoint.pt` (the final
model), and `resume.pt` (model, optimizer, scheduler, and epoch state), plus
`progress.jsonl`, `summary.json`, and `best_validation.json`.
Model checkpoints retain `state_dict` and `metadata` payload keys. Progress logs
the epoch and mean training loss; the summary records completed training counters
and final-model native-space validation metrics. An existing `resume.pt` is
loaded automatically; reuse its output directory only with the same configuration.
The cache directory must be dedicated to the matching SPIDER data and labels.

## Evaluate and infer

```bash
python scripts/eval_2d.py --config configs/2d/ours.yaml --checkpoint outputs/2d/ours/best.pt --split validation --output outputs/2d/ours/validation --prediction-dir outputs/2d/ours/predictions
python scripts/eval_2d.py --config configs/2d/spider.yaml --checkpoint outputs/2d/spider/best.pt --split validation --output outputs/2d/spider/validation --prediction-dir outputs/2d/spider/predictions
python scripts/infer_2d.py --config configs/2d/ours.yaml --checkpoint outputs/2d/ours/best.pt --input data/ours/Segmentation/Middle_Slice --output outputs/2d/ours/masks
python scripts/infer_2d.py --config configs/2d/spider.yaml --checkpoint outputs/2d/spider/best.pt --input data/spider/extracted/images/images --output outputs/2d/spider/masks
```

Evaluation accepts `--data-root` and `--device` overrides, and `--split test`
selects the OURS held-out partition. It writes `per_case_metrics.json` and
`evaluation_summary.json`: class-wise Dice/HD95, foreground means, and distance
units (pixels for OURS; millimetres for SPIDER). HD95 aggregation excludes
infinite distances; a class with no finite distance remains infinite.

By default, OURS keeps only the largest connected component of each posterior
element class and sacrum; vertebral body and disc remain untouched. Use
`--no-ours-lcc` to disable that explicit option. SPIDER applies the same native
volume/slice cleanup used during training validation. `--no-postprocess` disables
all cleanup. In-training OURS validation remains unmodified. Evaluation and
inference share prediction and cleanup code, so exported masks match scored masks.

Inference accepts a dataset root or direct image directory and requires no labels.
It writes masks only. Exports are `<case_id>.npz` archives with a `mask` array of
class indices: `(1,H,W)` for OURS, or `(S,H,W)` in the oriented SPIDER coordinates.
These archives can be passed unchanged to
`scripts/report/spine/build_evidence.py --predicted-masks <directory>`.

