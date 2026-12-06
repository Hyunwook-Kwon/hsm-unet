# Measurement-grounded lumbar-spine reports

This pipeline turns segmentation masks into deterministic slice-level evidence, verbalizes each evidence record with an Ollama server, and judges each generated report against reference-mask evidence. It does not read image intensities to diagnose disease. Mask-derived descriptors are not clinical diagnoses.

Run commands from the repository root after installing the repository's Python dependencies. The data package must be importable (for a source checkout, set `PYTHONPATH=src`). No weights are included. Predicted masks are the `.npz` files written by `scripts/eval_2d.py --prediction-dir` or `scripts/infer_2d.py` (see [2D spine](2d_spine.md)).

## Mask and geometry conventions

### OURS (`aiss_sagittal`)

- Reference masks are single-channel six-class PNG files named `<case_id>M.png`. Set `--aiss-mask-suffix ''` for `<case_id>.png`, or supply another suffix.
- Reference intensities map exactly as follows: `0` background, `50` posterior element A, `100` posterior element B, `150` vertebral body, `200` intervertebral disc, `255` sacrum. Posterior labels remain neutral; they must not be renamed to more specific anatomy.
- Predictions are `<case_id>.npz`, with array key `mask`, shape `(1, H, W)`, and class indices `0, 1, 2, 3, 4, 5` in the same order. Reference and prediction must have the same spatial shape and orientation.
- Each PNG is a mid-sagittal slice; increasing row coordinate is caudal. No physical spacing is available. Distances are pixels (`mean_height_px`) and areas are square pixels (`total_area_px2`). Do not interpret these values as millimetres.
- Evidence retains the source schema's `study.dataset = "AISS"`; the CLI dataset key and output directory are `aiss_sagittal`.

### SPIDER (`spider`)

- Supply separate image/header and reference-mask directories containing matching `<series_id>.mha` MetaImages. Headers and any external pixel-data files they reference must remain together.
- Series identifiers end in `_t1`, `_t2`, or `_t2_SPACE`, which determine the sequence label. Images provide spacing and orientation, including `TransformMatrix`. Reference labels are the original SPIDER instance labels, not already collapsed semantic classes: vertebral labels `1`–`25` and partial vertebral labels `101`–`125`, canal `100`, and disc labels `201`–`225`.
- Reference volumes are loaded and sagittally oriented through `hsm_unet_2d.data.metaimage`, then collapsed through `hsm_unet_2d.data.spider.collapse_spider_target`. The collapsed classes are `0` background, `1` vertebra, `2` spinal canal, and `3` intervertebral disc.
- Predictions are `<series_id>.npz`, key `mask`, shape `(S, H, W)`, with those collapsed class indices, already in the same oriented coordinates as the loaded reference. Predictions are not reoriented a second time.
- Geometry uses physical spacing in millimetres. Areas are square millimetres. For each evidence condition independently, extraction selects the sagittal slice with largest canal area, or the centre slice when no canal exists. Thus paired conditions need not use the same slice. The caudal direction follows the header's superior direction cosines.

When predictions are supplied, their filenames define the case subset; every prediction needs its matching reference (and SPIDER image/header). Without `--predicted-masks`, all matching reference files are processed and only reference-mask evidence is written. Use a separate input directory per split; `--split` labels that directory and does not select patients from a larger directory.

## Deterministic evidence

The measurements and descriptor rules are shared across both evidence conditions:

- Connected components smaller than three pixels are excluded. Components below 0.2 times the class median area are ignored.
- Disc column filtering removes off-axis components; components less than 0.5 times the median disc length apart are one level. OURS additionally excludes discs caudal to the sacrum centroid when present.
- Border-touching disc components are partially imaged and not measured. Up to five fully imaged, most caudal discs are assessed. `D1` means the most caudal assessed disc, not an inferred anatomical vertebral level.
- Disc long-axis length is `sqrt(12 × long-axis variance)`; mean height is component area divided by that length. Heights are rounded to one decimal place before relative-height calculation. Relative height is mean height divided by the median height of the other assessed discs, requiring at least three assessed discs. Values below 0.75 are `reduced`; otherwise `preserved`.
- SPIDER canal AP diameter is canal area in the disc-height band divided by disc mean height. Bands are `below 10 mm`, `10 to <12 mm`, and `12 mm or more`. This geometric band does not establish stenosis.

Each evidence JSON contains:

| Field | Contents |
| --- | --- |
| `study` | Evidence ID, dataset, split, case/series ID, MRI sequence, plane, mask provenance, units, extraction and measurement versions; SPIDER also has in-plane spacing |
| `vertebrae` | Class presence, segmented area, and segmentation-state descriptors |
| `disc_class` | Disc class presence and area, assessed level count, and reduced-relative-height count |
| `discs` | Ordered relative level names, availability, mean and relative heights, height bands |
| `canal` | OURS: `not_assessed`; SPIDER: presence, area, narrowest AP diameter/band, and per-level AP measurements/bands |
| `posterior_elements`, `sacrum` | OURS-only class presence and areas |
| `label_contract` | Units and physical-spacing availability; OURS neutral posterior-label meanings |

Unavailable measurements use `not_assessed`. Class absence is distinct from an unassessed measurement. QC includes partial-level counts, heights, centroids, and SPIDER slice selection. The manifest records extraction rules and processed case count, not model performance.

## Evidence extraction: both conditions

The examples produce both `reference_mask` and `predicted_mask` records for each case. Replace only the relative data paths and split labels for your data.

```bash
export PYTHONPATH=src

python scripts/report/spine/build_evidence.py \
  --dataset aiss_sagittal --split test \
  --reference-masks data/aiss_sagittal/test/masks \
  --predicted-masks outputs/masks/aiss_sagittal/test \
  --output outputs/spine/evidence

python scripts/report/spine/build_evidence.py \
  --dataset spider --split validation \
  --reference-masks data/spider/validation/masks \
  --images data/spider/validation/images \
  --predicted-masks outputs/masks/spider/validation \
  --output outputs/spine/evidence
```

Outputs:

- `outputs/spine/evidence/<dataset>/<split>/<id>__reference_mask.json`
- `outputs/spine/evidence/<dataset>/<split>/<id>__predicted_mask.json`
- `outputs/spine/evidence/metadata/<dataset>/<split>/qc.json`
- `outputs/spine/evidence/metadata/<dataset>/<split>/manifest.json`

Distinct dataset/split directories coexist. Re-extracting the same dataset/split replaces its evidence and metadata; use a fresh run root when changing masks or extraction inputs so cached reports cannot be mistaken for new outputs.

## Ollama setup and generation

Start an Ollama server accessible from the machine running these scripts, and pull models into that server:

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
ollama pull llama3.1:70b
ollama pull medgemma:27b-it-q4_K_M
ollama pull gpt-oss:120b
```

Generation defaults to both listed generator models. This explicit command processes both datasets and both evidence conditions:

```bash
python scripts/report/spine/report_ollama.py generate \
  --root outputs/spine \
  --datasets aiss_sagittal spider \
  --models llama3.1:70b medgemma:27b-it-q4_K_M \
  --sources reference_mask predicted_mask \
  --ollama-host "$OLLAMA_HOST" --ollama-context 4096 --workers 1
```

The server receives native `/api/chat` requests with `stream: false`, temperature `0`, seed `13`, `num_predict: 1600`, and `num_ctx: 4096`. `--ollama-context` changes the context-window setting. The host defaults to `OLLAMA_HOST`, or `http://127.0.0.1:11434` when unset. The user message contains the evidence, display precision, and required section names. The exact system instruction has six sections: Study context; Vertebral findings; Disc findings; Canal and posterior-element findings; Quantitative measurements; Traceability. Inspect the exact text under `prompts/spine/`.

Generation writes one JSON per case, model, and condition to `outputs/spine/reports/<model-slug>/<dataset>/<split>/<id>__<condition>.json`. Slugs replace `:` with `-`, so the default directories are `llama3.1-70b` and `medgemma-27b-it-q4_K_M`. Each record contains the report, root-relative evidence path, model, decoding settings, context, and finish reason. The actual generation system text is also recorded in `outputs/spine/prompts/generator_system.json`.

Existing reports are skipped. `--limit N` limits pending records per model, and `--workers N` controls concurrent requests to the same local server. A single worker is the default to avoid concurrent model loading pressure. Keep reference evidence available for judging predicted-mask reports.

## Judging: both conditions

The rubric judge and optional claim judge both use the Ollama server, default model `gpt-oss:120b`, and temperature `0`. Both conditions are compared against the matching reference-mask evidence, never against predicted-mask evidence as truth.

```bash
for model in llama3.1:70b medgemma:27b-it-q4_K_M; do
  python scripts/report/spine/report_ollama.py judge \
    --root outputs/spine --generator "$model" --kind rubric \
    --sources reference_mask predicted_mask \
    --judge-model gpt-oss:120b \
    --ollama-host "$OLLAMA_HOST" --ollama-context 4096 --workers 1

  python scripts/report/spine/report_ollama.py judge \
    --root outputs/spine --generator "$model" --kind claims \
    --sources reference_mask predicted_mask \
    --judge-model gpt-oss:120b \
    --ollama-host "$OLLAMA_HOST" --ollama-context 4096 --workers 1
done
```

Judge requests use seed `13` and the selected context window, with `num_predict: 12000` for rubric judgments and `16000` for claims. Context limits apply to prompt and response together; raise `--ollama-context` if the server/model supports it and long evidence or responses need more space. A length finish reason is retained for inspection. HTTP requests retry transient local-server failures up to five attempts with exponential delays; unparseable judge replies receive up to two attempts. Exhausted failures produce a nonzero exit status. A failed-to-parse verdict is retained with `parsed: null` and is retried on the next run.

Outputs mirror the report paths under `outputs/spine/judge_rubric/<model-slug>/...` and `outputs/spine/judge_claims/<model-slug>/...`. Records contain root-relative report and reference-evidence paths, judge settings, source-fact count, parsed verdict, raw reply, finish reason, and per-report deterministic checks. Existing parsed verdicts are skipped.

The rubric judges finding, severity, anatomical attribution, and clinical plausibility; numeric fidelity uses a 15% source tolerance. Critical errors are source-present structure false negatives, stated/listed level-count errors, level misattribution, height-band inversions, and canal values crossing the 10 mm boundary. Mere omissions are not critical errors. Disagreement between `10 to <12 mm` and `12 mm or more` is a severity error, not a critical canal inversion.

Claim outputs label factual claims as supported, distorted, or unsupported and identify omitted indexed source facts; per-report precision, recall, and F1 are retained. Deterministic checks use a numeric matching rule (within the larger of 5% of a source value and 0.5), level/structure-attributed categorical checks, six-section format compliance, emptiness, and generation truncation. Numeric checks are recorded against both supplied and reference evidence. These checks are not aggregate statistics or diagnostic-accuracy estimates. No summary tables are produced.
