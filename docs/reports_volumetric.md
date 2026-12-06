# Volumetric segmentation-grounded reports

The reporting layer follows **mask → deterministic evidence → constrained verbalization on an Ollama server → Ollama judge**. Brain uses BraTS-GLI labels; cardiac uses paired ACDC ED/ES masks and patient information; abdomen uses AMOS22 organ labels. The reports are synthetic research outputs, not clinical interpretations. A judge measures agreement with the supplied evidence, not diagnostic correctness.

Run commands from the repository root with the package installed, or set `PYTHONPATH=src`. Dependencies for the basic commands are NumPy, SciPy and NiBabel. Ollama transport uses only Python's standard library.

## Ollama and decoding

Start an Ollama server and obtain the models on that server:

```bash
ollama pull llama3.1:70b
ollama pull medgemma:27b-it-q4_K_M
ollama pull gpt-oss:120b
export OLLAMA_HOST=http://127.0.0.1:11434
export PYTHONPATH=src
```

Every generation command accepts `--model`, `--ollama-host`, `--temperature`, `--seed`, and `--max-tokens`. The host defaults to `OLLAMA_HOST`, falling back to `http://127.0.0.1:11434`. Generator defaults are `llama3.1:70b`, temperature 0 and seed 13. Both generators use the same prompts. Brain's default output budget is 900 tokens; cardiac and abdomen use 700. Requests use native `/api/chat`, `stream: false`, and `options.temperature`, `options.seed`, `options.num_predict`.

Judges default to `gpt-oss:120b`, temperature 0 and seed 13. Their `--temperature` option accepts only 0. Rubric judging requests 4000 tokens; claim judging requests 8000. For models whose name contains `gpt-oss`, generation reserves at least 1200 tokens to allow hidden reasoning before final content, and forces temperature 0. Empty final content raises an error, even if reasoning was returned. HTTP, missing-input and malformed-verdict failures are surfaced rather than replaced with fabricated reports.

## Input layouts and evidence conditions

### Brain / BraTS-GLI

`--cohort` is a JSON list of case IDs. Reference masks normally reside at `CASE/CASE-seg.nii.gz` relative to `--mask-dir`. Labels are 0 background, 1 non-enhancing/necrotic core, 2 edema, 3 enhancing tumor. The same generator accepts predicted masks through `--mask-source predicted`, an independent `--mask-dir`, and `--mask-pattern` (a relative path with `{case}` substitution).

The measurements comprise physical volumes, ratios and axis-aligned extent. Atlas-based measurements (midline shift, ventricular compression, structure involvement) follow BTReport (Heras Rivera et al., MIDL 2026) and are not part of this repository; those evidence fields are absent and the report states them as not assessed. Predicted masks must already be aligned with the original image; `scripts/infer_3d.py` and `scripts/eval_3d.py --save-predictions` write them (see [3D evaluation and inference](3d_evaluation.md)).

```bash
for model in llama3.1:70b medgemma:27b-it-q4_K_M; do
  python scripts/report/volumetric/generate_brain.py \
    --cohort data/brats_cases.json \
    --mask-dir data/brats --mask-source reference \
    --out-dir outputs/reports/brain --model "$model" \
    --ollama-host "$OLLAMA_HOST" --temperature 0 --seed 13
  python scripts/report/volumetric/generate_brain.py \
    --cohort data/brats_cases.json \
    --mask-dir data/predictions/brats --mask-pattern '{case}_pred.nii.gz' \
    --mask-source predicted --out-dir outputs/reports/brain --model "$model" \
    --ollama-host "$OLLAMA_HOST" --temperature 0 --seed 13
done
```

### Cardiac / ACDC

`--acdc-root` contains `patientNNN/Info.cfg` with ED/ES frame numbers and available Height/Weight/Group entries, alongside `patientNNN_frameNN_gt.nii.gz`. Predicted masks are `patientNNN_frameNN_pred.nii.gz` directly under `--pred-dir`. Both phases must be present and must retain native spacing. Labels follow ACDC: 1 RV, 2 myocardium, 3 LV. Optional `--only patient001,patient002` selects patients.

```bash
for model in llama3.1:70b medgemma:27b-it-q4_K_M; do
  python scripts/report/volumetric/generate_cardiac.py \
    --acdc-root data/acdc/training --mask-source reference \
    --out-dir outputs/reports/cardiac --model "$model" \
    --ollama-host "$OLLAMA_HOST" --temperature 0 --seed 13
  python scripts/report/volumetric/generate_cardiac.py \
    --acdc-root data/acdc/training --pred-dir data/predictions/acdc \
    --mask-source predicted --out-dir outputs/reports/cardiac --model "$model" \
    --ollama-host "$OLLAMA_HOST" --temperature 0 --seed 13
done
```

### Abdomen / AMOS22

For reference evidence, `--npz-dir` contains `CASE.npz` with `mask` and optional `image`. `--cohort` optionally supplies a JSON list, or `{"cases": [...]}` whose entries are case-ID strings or objects with `case_id`/`cid`. Without it, NPZ files determine the cases. `--limit` optionally selects the first cases.

When available, `--original-root` (or its `amos22/` child) contains `imagesTr`/`labelsTr` or `imagesVa`/`labelsVa`; the existing `labelssTr`/`labelssVa` layouts are also accepted. Image and label filenames may be `CASE.nii.gz` or `CASE_0000.nii.gz`. Original images and labels are preferred to NPZ evidence. Without original pairs, the unchanged NPZ measurements omit absolute volumes/diameters when spacing is unavailable and omit HU measurements for normalized intensities.

Predicted evidence uses original-space `CASE_pred.nii.gz` files under `--pred-dir`, with matching original CT images under `--original-root`. This repository ships no AMOS22 segmentation configuration, so these masks come from your own 15-organ model. Without a cohort, predicted filenames determine the cases. A missing CT image leaves HU fields unavailable; physical mask-derived measurements remain available. The AMOS label map and measurement functions are preserved in `report/metrics/abdomen_metrics.py`.

```bash
for model in llama3.1:70b medgemma:27b-it-q4_K_M; do
  python scripts/report/volumetric/generate_abdomen.py \
    --npz-dir data/preprocessed/amos22 --original-root data/amos22 \
    --cohort data/amos_cases.json --mask-source reference \
    --out-dir outputs/reports/abdomen --model "$model" \
    --ollama-host "$OLLAMA_HOST" --temperature 0 --seed 13
  python scripts/report/volumetric/generate_abdomen.py \
    --pred-dir data/predictions/amos22 --original-root data/amos22 \
    --cohort data/amos_cases.json --mask-source predicted \
    --out-dir outputs/reports/abdomen --model "$model" \
    --ollama-host "$OLLAMA_HOST" --temperature 0 --seed 13
done
```

## Outputs

Each generator writes one report per case, model and mask condition to:

```text
OUT_DIR/MODEL_SLUG/{reference,predicted}/CASE/
  metadata.json
  findings.json
  report.txt
  generation.json
```

Model slugs are lowercase with non-alphanumeric runs replaced by underscores: `llama3_1_70b` and `medgemma_27b_it_q4_k_m`. `generation.json` records the model, decoding arguments, token counts, domain and evidence condition. Brain augmentation also writes intermediate atlas files below `CASE/atlas/`. Running a command again replaces its outputs for that same model/condition/case; separate roots are needed for different evidence configurations or decoding settings.

## Deterministic extraction without generation

The extractor writes `metadata_gt.json`, `metadata_pred.json`, and matching `findings_*.json` directly to `--out-dir` for the supplied sources. It does not call an LLM, compare reports or generate predictions. Its brain volume helper retains the original extractor's rounding convention (which differs from the brain generation helper).

```bash
python scripts/report/volumetric/extract_metadata.py --domain brain --case CASE \
  --gt-seg data/brats/CASE/CASE-seg.nii.gz --pred-seg data/predictions/brats/CASE_pred.nii.gz \
  --out-dir outputs/evidence/brain/CASE
python scripts/report/volumetric/extract_metadata.py --domain cardiac --case patient001 \
  --gt-ed data/acdc/training/patient001/patient001_frame01_gt.nii.gz \
  --gt-es data/acdc/training/patient001/patient001_frame12_gt.nii.gz \
  --pred-ed data/predictions/acdc/patient001_frame01_pred.nii.gz \
  --pred-es data/predictions/acdc/patient001_frame12_pred.nii.gz \
  --info data/acdc/training/patient001/Info.cfg --out-dir outputs/evidence/cardiac/patient001
python scripts/report/volumetric/extract_metadata.py --domain abdomen --case CASE \
  --gt-seg data/amos22/labelsTr/CASE.nii.gz --pred-seg data/predictions/amos22/CASE_pred.nii.gz \
  --image data/amos22/imagesTr/CASE.nii.gz --out-dir outputs/evidence/abdomen/CASE
```

For cardiac, replace the illustrative ED/ES filenames with the frames specified by that patient's `Info.cfg`. At least one mask source is required, and each cardiac source requires both phases.

## Ollama judging

Judges consume generator outputs: `--reports-dir` contains `CASE/report.txt`, and `--metadata-dir` contains `CASE/metadata.json`. Both paths are explicit. Use reference metadata to measure propagation to reference evidence, or predicted metadata to measure faithfulness to the predicted-mask input. Keep this distinction when interpreting the verdicts. Judges write a JSON object with settings and `per_case` verdicts to `--output`; they do not compute NLP text metrics or bootstrap statistics. Claim judgments additionally report supported/distorted/unsupported counts and source-fact precision/recall/F1. Rubric judgments retain the four fidelity axes, error counts, denominators, critical-error label and reason. Claim and rubric key-fact builders are those of the source scripts; full flattened metadata is additionally supplied to the claim judge.

The following judges both models, all three domains and both evidence conditions against reference-mask evidence:

```bash
for domain in brain cardiac abdomen; do
  for slug in llama3_1_70b medgemma_27b_it_q4_k_m; do
    for condition in reference predicted; do
      python scripts/report/volumetric/judge_claims.py \
        --domain "$domain" --reports-dir "outputs/reports/$domain/$slug/$condition" \
        --metadata-dir "outputs/reports/$domain/$slug/reference" \
        --output "outputs/judgments/$domain/$slug/${condition}_claims.json" \
        --ollama-host "$OLLAMA_HOST" --judge-model gpt-oss:120b --temperature 0 --seed 13
      python "scripts/report/volumetric/judge_rubric_${domain}.py" \
        --reports-dir "outputs/reports/$domain/$slug/$condition" \
        --metadata-dir "outputs/reports/$domain/$slug/reference" \
        --output "outputs/judgments/$domain/$slug/${condition}_rubric.json" \
        --ollama-host "$OLLAMA_HOST" --judge-model gpt-oss:120b --temperature 0 --seed 13
    done
  done
done
```

For faithfulness to each report's own input, set `--metadata-dir` to the same path as `--reports-dir` and use a separate output filename. Rubric numeric tolerance is configurable with `--tolerance-pct`, defaulting to 15 percent. `--limit N` reproducibly samples cases using `--seed`; 0 (default) processes all cases. Prompts and exact template mappings are published in `prompts/volumetric/`.
