# HSM-UNet

Code for the master's thesis **"HSM-UNet: Lightweight Topology-Aware Segmentation for
Traceable, Evidence-Grounded Radiology Reporting"** (Hyunwook Kwon, Department of Artificial
Intelligence and Data Science, Sejong University).

HSM-UNet is a depthwise-separable U-Net of about 0.3 M parameters whose sequence path
combines **H**ilbert serialization, window-local **S**inkhorn soft alignment, and
**M**amba-2 state-space mixing. Segmentation masks are converted into deterministic
measurements (an *evidence record*); a language model served by Ollama only verbalizes that
record, and a second model served by Ollama judges the report against it.

```mermaid
flowchart LR
  I[Image] --> S[HSM-UNet 2D / 3D]
  S --> M[Mask]
  M --> E[Deterministic measurements = evidence record]
  E --> G[Constrained verbalization, Ollama]
  G --> R[Report]
  E --> J[Rubric and claim judges, Ollama]
  R --> J
```

## What is in this repository

| Part | Location | Notes |
|---|---|---|
| 3D model, data settings, training, evaluation, inference | `src/hsm_unet/`, `configs/3d/`, `scripts/{train,eval,infer}_3d.py`, `scripts/data/` | BraTS-GLI, ACDC |
| 2D model, data settings, training, evaluation, inference | `src/hsm_unet_2d/`, `configs/2d/`, `scripts/{train,eval,infer}_2d.py` | OURS (AISSLab sagittal lumbar-spine MRI), SPIDER |
| Evidence extraction and report generation / judging on Ollama | `src/hsm_unet/report/`, `scripts/report/volumetric/`, `scripts/report/spine/` | brain, cardiac, abdomen, lumbar spine |
| Prompts, verbatim | `prompts/volumetric/`, `prompts/spine/` | generation, rubric judge, claim judge |

Not included: trained weights, datasets, split lists, generated reports, and evaluation results.

| Model | Encoder / bottleneck widths | Sequence path | Parameters |
|---|---|---|---|
| 3D HSM-UNet | 16-32-64 / 128 | HSM block before the bottleneck + Mamba-2 bottleneck block | 0.287 M (BraTS-GLI), 0.286 M (ACDC) |
| 2D HSM-UNet | 16-32-64 / 128 | same design with 2D operators and a 2D Hilbert curve | 0.270 M |

## Installation

Python 3.10 and a CUDA GPU are required for training (`mamba-ssm` is CUDA-only).

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements/torch-cu128.txt     # choose the build matching your driver
pip install -e .
pip install -r requirements/mamba.txt
```

## Training

```bash
# 3D (see docs/3d_volumetric.md for data preparation)
python scripts/train_3d.py --config configs/3d/brats_gli.yaml
python scripts/train_3d.py --config configs/3d/acdc.yaml

# 2D (see docs/2d_spine.md for the expected data layout)
python scripts/train_2d.py --config configs/2d/ours.yaml   --data-root data/ours   --output outputs/2d/ours
python scripts/train_2d.py --config configs/2d/spider.yaml --data-root data/spider --output outputs/2d/spider
```

| Dataset | Config | Learning rate |
|---|---|---|
| BraTS-GLI | `configs/3d/brats_gli.yaml` | 2e-4 |
| ACDC | `configs/3d/acdc.yaml` | 5e-4 |
| OURS | `configs/2d/ours.yaml` | 1e-3 |
| SPIDER | `configs/2d/spider.yaml` | 2e-4 |

All models use AdamW, a cosine learning-rate schedule, a Dice + cross-entropy loss with deep
supervision, and checkpoint selection on the validation Dice. The configuration files carry
the per-dataset values. Split ratios and seeds are chosen by the user.

## Evaluation and inference

```bash
# 3D: native-grid label NIfTI, Dice and HD95 in millimetres (docs/3d_evaluation.md)
python scripts/eval_3d.py  --config configs/3d/acdc.yaml --checkpoint outputs/3d/acdc/checkpoints/best_model.pt \
    --raw-root data/raw/acdc/training --cases data/manifests/acdc/val.json --output outputs/evaluation/acdc --save-predictions
python scripts/infer_3d.py --config configs/3d/acdc.yaml --checkpoint outputs/3d/acdc/checkpoints/best_model.pt \
    --input data/raw/acdc/training --output outputs/predictions/acdc

# 2D: per-class Dice and HD95, optional mask export (docs/2d_spine.md)
python scripts/eval_2d.py  --config configs/2d/ours.yaml --checkpoint outputs/2d/ours/best.pt --split validation \
    --output outputs/2d/ours/validation --prediction-dir outputs/2d/ours/predictions
python scripts/infer_2d.py --config configs/2d/ours.yaml --checkpoint outputs/2d/ours/best.pt \
    --input data/ours/Segmentation/Middle_Slice --output outputs/2d/ours/masks
```

The exported masks are the predicted-mask input of the report scripts below.

## Reports on an Ollama server

```bash
ollama pull llama3.1:70b            # generator
ollama pull medgemma:27b-it-q4_K_M  # generator
ollama pull gpt-oss:120b            # judge
export OLLAMA_HOST=http://127.0.0.1:11434
```

Generators run at temperature 0 with seed 13, the judge at temperature 0. One report is
generated per case, model, and evidence condition (reference-mask or predicted-mask
evidence); both conditions use the same prompt and are judged against reference-mask
evidence.

- Brain, cardiac, abdomen: [`docs/reports_volumetric.md`](docs/reports_volumetric.md)
- Lumbar spine: [`docs/reports_spine.md`](docs/reports_spine.md)
- Prompt texts: [`prompts/`](prompts/)

The brain evidence-to-report design follows BTReport (Heras Rivera et al., MIDL 2026). Its
atlas-based measurements (midline shift, ventricular compression, structure involvement) are
not included here, so brain reports use the volumetric evidence only.

## Datasets

| Dataset | Source |
|---|---|
| BraTS-GLI | BraTS 2023 adult glioma challenge |
| ACDC | Automated Cardiac Diagnosis Challenge |
| AMOS22 | Multi-Modality Abdominal Multi-Organ Segmentation Challenge 2022 (abdominal reports only; masks are supplied by the user) |
| OURS | LSS MRI AISSLab Dataset, Mendeley Data, [doi:10.17632/rgb77xm3jf.4](https://doi.org/10.17632/rgb77xm3jf.4) |
| SPIDER | Lumbar spine MRI segmentation dataset (van der Graaf et al.) |

Each dataset remains under the license of its provider. Scripts read them from local
paths; none is redistributed.

## Citation

See [`CITATION.cff`](CITATION.cff). The 3D model and the volumetric report layer were first
presented in: H. Kwon, M. Raza, O. F. Abdulmahmod, A. Habib, Y. H. Gu, M. A. Al-antari,
"HSM-UNet: Ultra-Lightweight Topology-Aware 3D Medical Segmentation with Grounded
Reporting," IEEE-EMBS BHI 2026.

## License and disclaimer

Code: [Apache License 2.0](LICENSE). This is research software. It is not a
medical device and must not be used for diagnosis, treatment planning, or patient
management.
