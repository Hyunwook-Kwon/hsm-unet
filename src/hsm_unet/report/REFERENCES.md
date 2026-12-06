# Extended deterministic metrics for cross-domain RRG (cardiac / abdomen)

This document records the additional segmentation-derived quantitative metrics
added to the BTReport-style pipeline for the **cardiac (ACDC)** and
**abdomen (AMOS22)** domains, with clinical rationale, thresholds, derivability,
and references. All metrics are computed deterministically from the segmentation
(plus the source image where noted), then mapped to findings by the ontology.

Implemented in:
- `src/hsm_unet/report/metrics/cardiac_metrics.py`
- `src/hsm_unet/report/metrics/abdomen_metrics.py`
- finding rules: `src/hsm_unet/report/ontology.py`

---

## Cardiac (ACDC: RV / MYO / LV at end-diastole + end-systole)

ACDC `Info.cfg` provides **Height** and **Weight**, enabling BSA normalization
(Mosteller: BSA = sqrt(height_cm * weight_kg / 3600)), which is the clinical
standard for chamber-size reference ranges.

| Metric | Detects | Threshold / rule | Derived from |
|---|---|---|---|
| LVEDVi, LVESVi, RVEDVi (mL/m²) | chamber dilation vs sex/BSA norms | LVEDVi M>106 / F>96 → dilated (UK Biobank ±2SD) | EDV/ESV ÷ BSA |
| LV mass index (g/m²) | LV hypertrophy | M>85 / F>81 → increased | MYO(ED)·1.05 ÷ BSA |
| LV mass/volume ratio (g/mL) | concentric remodeling | >1.1 concentric (HCM/HTN) | LV mass ÷ LVEDV |
| RV/LV EDV ratio | RV volume overload | >1.2 → RV enlargement relative to LV | RVEDV ÷ LVEDV |
| LV–RV stroke-volume mismatch | valvular regurgitation / shunt | \|LV_SV−RV_SV\|/max >0.25 | both ventricle SV |
| Sphericity index | LV remodeling (spherical) | EDV ÷ (π/6·L³); >0.38 spherical | LV cavity + long axis |
| Wall thickness / thickening % | hypertrophy + contractility | wall>12 mm hypertrophy; (ES−ED)/ED<0.3 hypokinetic | MYO geometry ED/ES |
| **ACDC disease pattern** | NOR / DCM / HCM / MINF / RV | rule combo (see below) | EF + volumes + mass |

**ACDC 5-class pattern rules** (mirrors the ACDC challenge diagnostic labels):
- **DCM** (dilated): LVEDVi elevated + LVEF < 40 %
- **HCM** (hypertrophic): LV mass index elevated / wall > 12 mm + LVEF preserved (≥50 %) + non-dilated cavity
- **MINF** (prior MI / systolic HF): LVEF < 40 % without LV dilatation/hypertrophy
- **RV** (abnormal RV): RVEF < 45 % or RV/LV EDV ratio > 1.2
- **NOR**: none of the above

### Cardiac references
1. Kawel-Boehm N, et al. *Reference ranges ("normal values") for cardiovascular
   magnetic resonance (CMR) in adults and children: 2020 update.* J Cardiovasc
   Magn Reson 2020;22:87. doi:10.1186/s12968-020-00683-3 — EDV/ESV/SV/EF/mass,
   **BSA indexing**, **sphericity index**, mass/volume, RV reference ranges.
2. Petersen SE, et al. *Reference ranges for cardiac structure and function using
   CMR in Caucasians from the UK Biobank.* J Cardiovasc Magn Reson 2017;19:18 —
   indexed LV/RV volume & mass sex-specific limits.
3. Maceira AM, et al. *Normalized LV systolic and diastolic function by SSFP CMR.*
   J Cardiovasc Magn Reson 2006;8:417 — sphericity index, geometric parameters.
4. Bernard O, et al. *Deep Learning Techniques for Automatic MRI Cardiac
   Multi-structures Segmentation and Diagnosis: Is the Problem Solved? (ACDC).*
   IEEE TMI 2018;37(11):2514 — ACDC dataset & 5-class diagnostic definitions.

---

## Abdomen (AMOS22: multi-organ CT)

AMOS provides the **CT image** (Hounsfield units), enabling attenuation-based
findings (e.g., hepatic steatosis) in addition to pure volumetry.

| Metric | Detects | Threshold / rule | Derived from |
|---|---|---|---|
| **Liver-to-spleen volume ratio** | hepatic fibrosis / cirrhosis severity, decompensation | < 2.5–3.0 trending low → fibrosis risk | liver_vol ÷ spleen_vol |
| **Total kidney volume (TKV)** | CKD / ADPKD, GFR prediction | enlarged TKV (ADPKD); small → atrophy | L+R kidney vol |
| **Liver mean HU** | hepatic steatosis (fatty liver) | liver HU < 40, or (liver−spleen HU) < −10 | seg ∩ CT image HU |
| **Aortic diameter** | abdominal aortic aneurysm | max axial diameter > 3.0 cm | aorta seg cross-section |
| **Organ absence** | nephrectomy/splenectomy/cholecystectomy | organ voxel count ≈ 0 | per-organ presence |
| **Elongation / flatness** | morphology abnormality (reliable: ICC>0.9) | shape outliers | PCA of organ mask |
| Hepatomegaly / splenomegaly | organomegaly | > P95 of normal volume | organ volume |
| Renal asymmetry | unilateral atrophy/obstruction | \|L−R\|/max > 0.2 | L vs R kidney vol |

Note: sphericity / skewness / kurtosis are **less reliable** (outlier-sensitive,
ICC 0.3–0.8) per Park et al.; prefer volume, mean HU, elongation, flatness.

### Abdomen references
1. Park J, et al. *Automated abdominal organ segmentation algorithms for
   non-enhanced CT for volumetry and 3D radiomics analysis.* Abdom Radiol 2024.
   doi:10.1007/s00261-024-04581-5 — organ volumetry accuracy; shape-feature
   (elongation/flatness reliable, sphericity/skewness/kurtosis unreliable).
2. Kwon JH, et al. *Liver-to-spleen volume ratio automatically measured on CT
   predicts decompensation in B-viral compensated cirrhosis.* Korean J Radiol
   2021;22:1985 — liver/spleen volume ratio prognostic.
3. Liu P, et al. *Liver and spleen volume variations in patients with hepatic
   fibrosis.* World J Gastroenterol 2009;15:3298.
4. Grantham JJ, Torres VE. *The importance of total kidney volume in evaluating
   progression of polycystic kidney disease.* Nat Rev Nephrol 2016;12:667.
5. Graffy PM, et al. *Automated liver fat quantification at nonenhanced abdominal
   CT for population-based steatosis assessment.* Radiology 2019;293:334 —
   liver mean HU for steatosis.
6. Pickhardt PJ, et al. *Automated abdominal CT biomarkers for opportunistic
   screening for metabolic syndrome.* AJR 2021;216:85 — organ HU/volume biomarkers.
7. Ji Y, et al. *AMOS: A Large-Scale Abdominal Multi-Organ Benchmark for Versatile
   Medical Image Segmentation.* NeurIPS 2022 — AMOS22 dataset (15 organs).
