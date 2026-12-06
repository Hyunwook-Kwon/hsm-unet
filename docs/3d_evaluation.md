# 3D evaluation and inference

Run from the repository root with `PYTHONPATH=src` and the training environment, including Mamba-2, installed. Raw inputs are NIfTI images; inference does not consume training NPZ files. Use the same resolved model configuration as the checkpoint.

## Commands

```bash
export PYTHONPATH=src
python scripts/infer_3d.py --config configs/3d/brats_gli.yaml \
  --checkpoint outputs/3d/brats_gli/checkpoints/best_model.pt \
  --input data/raw/brats_gli --cases data/manifests/brats_gli/val.json \
  --output outputs/predictions/brats_gli
python scripts/eval_3d.py --config configs/3d/brats_gli.yaml \
  --checkpoint outputs/3d/brats_gli/checkpoints/best_model.pt \
  --raw-root data/raw/brats_gli --cases data/manifests/brats_gli/val.json \
  --output outputs/evaluation/brats_gli --save-predictions

python scripts/infer_3d.py --config configs/3d/acdc.yaml \
  --checkpoint outputs/3d/acdc/checkpoints/best_model.pt \
  --input data/raw/acdc/training --cases data/manifests/acdc/val.json \
  --output outputs/predictions/acdc
python scripts/eval_3d.py --config configs/3d/acdc.yaml \
  --checkpoint outputs/3d/acdc/checkpoints/best_model.pt \
  --raw-root data/raw/acdc/training --cases data/manifests/acdc/val.json \
  --output outputs/evaluation/acdc --save-predictions
```

Both commands accept `--device`, overriding the configuration. Inference accepts an individual BraTS case directory, ACDC patient directory or frame image, or a raw dataset root. Omit `--cases` to process all discovered inputs. Evaluation requires a manifest. Manifests are JSON lists or objects with a `cases` list; entries are case-ID strings or objects with `case_id` or `cid`. ACDC patient IDs select all available frames for that patient; frame IDs select individual volumes. Missing requested cases or reference masks are errors.

## Shared preprocessing and native-grid restoration

The preprocessing CLIs and inference use `hsm_unet.data.preprocess`. Geometry records retain the input NIfTI, original shape/affine/header, forward and inverse orientation transforms, LPS shape, crop slices, resampling factors and processed shape. Restoration writes unsigned-byte labels with the original image shape, affine, voxel spacing, qform and sform. Header geometry is preserved; the intensity datatype and scaling necessarily describe labels rather than source intensities.

### BraTS-GLI

Modalities are ordered T1 contrast, T1 native, T2 FLAIR and T2 weighted, using the dataset profile's filename suffixes. Images are reoriented to LPS, normalized channelwise using nonzero-voxel z-scores, and cropped to the union brain bounding box. Training masks map enhancing label 4 to internal label 3.

Inference averages logits across overlapping cubic windows of side 128 with half-window overlap. Flip TTA averages all combinations of the three spatial axes before sigmoid. Region thresholds produce WT, TC and ET masks; the dataset profile merges them into labels. The crop is pasted into the full LPS grid and inverse orientation restores the native grid without resampling.

`inference.enhancing_label: auto` writes enhancing label 4 when an available input reference mask contains 4, otherwise 3. For unlabeled inputs whose convention is known to be 4, explicitly set this key to 4 in an inheriting configuration. Internal inference and evaluation always use the profile's label 3 for ET.

### ACDC

Images are reoriented to LPS, clipped at the first and ninety-ninth percentiles and z-score normalized. The entire normalized volume is resized to `data.target_size` using trilinear interpolation with `align_corners=False`. The thesis configuration uses an in-plane size of 192 and a slice dimension of 16.

All combinations of spatial flips are averaged in logit space. Sigmoid probabilities are thresholded in RV/MYO/LV order at 0.35/0.45/0.45. LV retains its largest 6-connected component. The profile merges regions with labels 1 RV, 2 myocardium, 3 LV, with later regions taking precedence on overlaps.

Thresholding and component cleanup happen on the resized grid, then the label volume is resized to the LPS source shape with nearest-neighbour interpolation and inverse-oriented. Probabilities are not resized before thresholding.

## Inference configuration

The `inference` mapping is independent of in-training validation:

| Key | Meaning |
| --- | --- |
| `weights` | `auto`, `model`, or `ema`. A plain best-model state dict is loaded exactly as saved. A full training-state checkpoint uses `model`, or `ema` when requested; `auto` uses available EMA weights if the saved configuration permits EMA evaluation. Explicit `ema` requires a full training-state checkpoint. |
| `thresholds` | One threshold shared by all profile regions, or one threshold per region in profile order. |
| `largest_component` | Profile region names whose binary masks retain only their largest 6-connected component. |
| `sliding_window.enabled` | Use tiled inference instead of a single full-volume forward pass. |
| `sliding_window.patch_size` | Spatial window size for tiled inference. |
| `sliding_window.overlap` | Fractional overlap in [0, 1); final windows always cover the volume boundary. Small volumes are padded and cropped back. |
| `tta.enabled` | Enable flip TTA; average the unflipped prediction and all combinations of selected flips. |
| `tta.axes` | Distinct spatial axes chosen from 0, 1, 2, referring to LPS tensor axes. |
| `enhancing_label` | BraTS only: `auto`, 3 or 4 for output ET label convention. |

AMP uses the existing `amp.enabled` and `amp.dtype` settings on CUDA. Window accumulation is float32 on CPU. Model construction uses the training model factory with strict checkpoint loading. `best_model.pt` stores the selected state dict; `last_state.pt` additionally contains the online model, configuration, optimizer and optional EMA state. No architecture or head is guessed from checkpoint tensors.

## Evaluation outputs

All evaluation compares predictions and references on their native NIfTI grids. BraTS scores WT/TC/ET and ACDC scores RV/MYO/LV. Image-header voxel spacing sets physical units for surface distances.

- `per_case.json`: per-case spacing and region Dice, HD95 in millimetres and HD95 status.
- `per_case.csv`: flattened case/region measurements.
- `summary.json`: dataset, resolved inference protocol, missing-structure conventions and region means with defined/undefined HD95 counts and reasons.
- `mean.csv`: per-region means and HD95 denominators.
- `CASE_pred.nii.gz`: native-grid predictions, written only when `--save-predictions` is supplied to evaluation; inference always writes these files directly under its output directory.

Dice is 1 when prediction and reference are both empty, and 0 when exactly one is empty. HD95 uses the ninety-fifth percentile of pooled symmetric distances between 6-connected surfaces. It is undefined when either mask is empty: JSON records `null`, CSV leaves the value empty, and the status distinguishes both-empty, prediction-empty and reference-empty. HD95 means use defined cases only and always include undefined counts; an entirely undefined mean remains `null`.

## Reporting compatibility

Segmentation and reporting remain separate commands. The predicted masks are directly accepted by the volumetric report scripts:

```bash
python scripts/report/volumetric/generate_brain.py \
  --cohort data/manifests/brats_gli/val.json \
  --mask-dir outputs/predictions/brats_gli --mask-pattern '{case}_pred.nii.gz' \
  --mask-source predicted --out-dir outputs/reports/brain
python scripts/report/volumetric/generate_cardiac.py \
  --acdc-root data/raw/acdc/training --pred-dir outputs/predictions/acdc \
  --mask-source predicted --out-dir outputs/reports/cardiac
```

The brain report cohort must be a plain JSON list. Its measurements expect ET label 3, so use `inference.enhancing_label: 3` for reporting inputs whose reference convention is 4.

Cardiac reporting requires both ED and ES predictions named `patientNNN_frameNN_pred.nii.gz` and the corresponding original `Info.cfg`. When inferring only part of a cohort, select the corresponding patients with the report command's `--only` option. Report commands contact Ollama; neither inference nor evaluation calls a language model.
