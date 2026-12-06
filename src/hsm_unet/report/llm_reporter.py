from __future__ import annotations

import json
import os
import re
from pathlib import Path
import urllib.request


_SYSTEM_PROMPTS = {
    "brain": (
        "You are a neuroradiology report generation assistant. "
        "Use ONLY the provided quantitative data. "
        "Mark any missing value as 'not assessed'. "
        "Never hallucinate clinical details not present in the data."
    ),
    "cardiac": (
        "You are a cardiac MRI report generation assistant. "
        "Use ONLY the provided quantitative data. "
        "Mark any missing value as 'not assessed'. "
        "Never hallucinate clinical details not present in the data."
    ),
    "abdomen": (
        "You are an abdominal radiology report generation assistant. "
        "Use ONLY the provided quantitative data. "
        "Mark any missing value as 'not assessed'. "
        "Never hallucinate clinical details not present in the data."
    ),
}
_DEFAULT_SYSTEM_PROMPT = (
    "You are a radiology report generation assistant. "
    "Use ONLY the provided quantitative data. "
    "Mark any missing value as 'not assessed'. "
    "Never hallucinate clinical details not present in the data."
)


def _system_prompt(domain: str) -> str:
    return _SYSTEM_PROMPTS.get(domain, _DEFAULT_SYSTEM_PROMPT)


def _fmt_vol(vol_mm3: float | None) -> str:
    if vol_mm3 is None:
        return "not assessed"
    return f"{vol_mm3 / 1000:.2f} cm³"


def _fmt_ratio(ratio: float | None) -> str:
    if ratio is None:
        return "not assessed"
    return f"{ratio:.2f}"


def _fmt_shift(shift_mm: float | None) -> str:
    if shift_mm is None:
        return "not assessed"
    return f"{shift_mm:.1f} mm"


def _metadata_rows(meta: dict) -> str:
    vols = meta.get("tumor_volume_mm3", {})
    enh_r   = meta.get("enhancement_ratio")
    nec_r   = meta.get("necrosis_ratio")
    edema_r = meta.get("edema_ratio")

    label_meaning: dict[str, str] = meta.get("label_meaning") or {
        "WT": "Whole Tumor",
        "TC": "Tumor Core",
        "ET": "Enhancing Tumor",
    }

    rows = []
    for key, desc in label_meaning.items():
        rows.append(f"{desc} ({key}) volume: {_fmt_vol(vols.get(key))}")
    if vols.get("NC") is not None:
        rows.append(f"Necrosis (NC) vol:          {_fmt_vol(vols.get('NC'))}")
    if vols.get("ED") is not None:
        rows.append(f"Peritumoral edema (ED) vol: {_fmt_vol(vols.get('ED'))}")
    extent = meta.get("tumor_extent_cm") or {}
    if isinstance(extent, dict) and extent:
        dims = [extent.get("axis0_cm"), extent.get("axis1_cm"), extent.get("axis2_cm")]
        if all(isinstance(v, (int, float)) for v in dims):
            rows.append(
                "Estimated lesion dimensions: "
                f"{dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} cm "
                "(axis-aligned segmentation extent)"
            )
    rows += [
        f"Enhancement ratio (ET/WT):  {_fmt_ratio(enh_r)}",
        f"Necrosis ratio (NC/TC):     {_fmt_ratio(nec_r)}",
        f"Edema ratio (ED/WT):        {_fmt_ratio(edema_r)}",
        f"Estimated location:         {meta.get('anatomical_location', 'not assessed')}",
        f"Midline shift:              {_fmt_shift(meta.get('midline_shift_mm'))}",
    ]
    if meta.get("level_max_shift"):
        rows.append(f"Level of max midline shift: {meta.get('level_max_shift')}")
    if 'multifocality_count' in meta or 'is_multifocal' in meta:
        mfoc = meta.get('multifocality_count')
        is_mf = meta.get('is_multifocal')
        rows.append(
            f"Multifocality:              {mfoc if mfoc is not None else '?'} focus / "
            f"multifocal={bool(is_mf) if is_mf is not None else '?'}"
        )
    if 'cyst_present' in meta:
        cp = meta.get('cyst_present')
        ratio = meta.get('cyst_volume_ratio')
        extra = f" (ratio={ratio})" if ratio is not None else ""
        rows.append(f"Cyst:                       {'present' if cp else 'absent'}{extra}"
                    if cp is not None else "Cyst:                       not assessed")
    if 'edema_crosses_midline' in meta:
        ecm = meta.get('edema_crosses_midline')
        rows.append(f"Edema crosses midline:      {'yes' if ecm else 'no'}"
                    if ecm is not None else "Edema crosses midline:      not assessed")
    if 'margin_label' in meta:
        ml = meta.get('margin_label') or 'not assessed'
        ms = meta.get('margin_score')
        extra = f" (score={ms})" if ms is not None else ""
        rows.append(f"Tumor margin:               {ml}{extra}")
    return "\n".join(rows)


def _render_findings(decomp: dict) -> str:
    lines = []
    for f in decomp.get("findings", []):
        if f.get("present") is None:
            state = "not assessed"
        elif f.get("present"):
            state = f"PRESENT ({f['grade']})" if f.get("grade") else "PRESENT"
        else:
            state = "absent"
        lines.append(f"- {f['finding']}: {state}")
    block = "\n".join(lines)
    impr = decomp.get("impression", "")
    return f"{block}\n\nDeterministic impression: {impr}" if block else ""


_EXAMPLE_FINDINGS_BRAIN = """
1.
FINDINGS:
MASS EFFECT & VENTRICLES: There is at least 8 mm the left-to-right midline shift at
the level of the foramen of Monro. There is medialization of the left uncus without
frank herniation. The right lateral ventricle is enlarged, concerning for entrapment.
There is effacement of the frontal horn of the left lateral ventricle. There is left
frontal sulcal effacement. No tonsillar herniation. The basal cisterns are patent.
BRAIN/ENHANCEMENT: Within the left frontal lobe there is a rim-enhancing mass
which measures 3.4 x 3.2 x 3.5 cm. There is a focus of T2 hyperintensity centrally
within the mass which may represent necrosis. There is a large volume of surrounding
vasogenic edema.

2.
FINDINGS:
MASS EFFECT & VENTRICLES: The below described right parieto-occipital enhancing lesion exerts significant mass effect on the posterior atrium of the right lateral ventricle. Approximately 1.1 cm of right-to-left midline shift with broad diffuse effacement of the right-sided cerebral sulci. The cisterns are normal.
BRAIN: Right parieto-occipital lobe intrinsically T1 bright mass measuring 5.4 x 4.1 x 3.5 cm, with peripheral rim enhancement which is nodular-like at the posterior medial margins. Surrounding FLAIR abnormality likely from vasogenic edema within the right frontoparietal lobes with inferior extension into the superior right temporal lobe.

3.
FINDINGS:
MASS EFFECT & VENTRICLES: Effacement of the anterior horns of the lateral ventricles. There is approximately 5 mm of rightward midline shift of the anterior brain.
BRAIN: There is a large enhancing lesion, originating in the anterior paramedian left frontal lobe and crossing the corpus callosum. The lesion invades into the anterior aspect of the lateral ventricles and has multiple small enhancing satellite lesions in both frontal lobes. There is a large necrotic area in the left frontal component which measures up to 2.5 cm.
"""

_REPORT_TEMPLATE_BRAIN = """You are a radiologist generating a synthetic clinical MRI report.

Below are example FINDINGS sections taken from real brain tumor reports:

EXAMPLE FINDINGS:
{example_findings}

---

Your job is to generate a FINDINGS section in the same clinical style, but only using the metadata provided below.

Please abide strictly to the following rules (follow them exactly).

1) Use only the metadata provided for quantitative statements. Do NOT hallucinate any information that is not directly inferable.
2) Describe ONLY findings that are directly supported by the metadata or the deterministic findings below. Do not pad the report or add observations that are not in the data. The EXAMPLE FINDINGS above illustrate writing style only; never copy their mass-effect, midline, or ventricular statements.
3) Preserve the subsection structure from the example reports. Include exactly these subsections:
    a) MASS EFFECT & VENTRICLES
    b) BRAIN / ENHANCEMENT
4) Never mention imaging sequences other than T1n, T2w, T2 FLAIR, or T1-Gd. Do not mention diffusion, perfusion, spectroscopy, MRA, or other modalities.
5) Do not mention structures or measurements not present in the metadata.
6) Content rules for each subsection:
    a) MASS EFFECT & VENTRICLES: Report midline shift ONLY from the 'midline_shift_mm' field. If midline shift, ventricular, or mass-effect fields are not present in the metadata, write exactly: "Mass effect, ventricular status, and midline shift: not assessed." Do NOT describe ventricular effacement, herniation, sulcal effacement, or structural involvement when those fields are absent.
    b) BRAIN / ENHANCEMENT: Report lesion size in cm (from tumor_extent_cm), tumor compartment volumes in mL, and enhancement/necrosis/edema proportions from the provided ratios. Mention laterality, coarse location, multifocality, or cyst-like change ONLY if the corresponding field is present; otherwise omit it. Do not assert invasion/involvement unless a metadata field supports it.

DETERMINISTIC FINDINGS (already derived from segmentation — be consistent with these):
{findings_block}

[IMAGING DATA]
{data_block}

METADATA (subject {subject_id}):
{metadata_json}

---

Write the FINDINGS section now, using clinical radiology language.
"""

_REPORT_TEMPLATE_CARDIAC = """You are a radiologist generating a synthetic cardiac MRI report from quantitative measurements.

Your job is to generate a FINDINGS section and one-line IMPRESSION using exactly the subsection structure below.

Rules (follow exactly):
1) Use ONLY the metadata and deterministic findings below. Do NOT hallucinate.
2) Any value marked "not assessed" must be stated as "not assessed".
3) Preserve exactly these FINDINGS subsections:
    a) VENTRICULAR SIZE AND SYSTOLIC FUNCTION
    b) MYOCARDIUM AND GEOMETRY
    c) ACDC PHENOTYPE SUMMARY
4) Do not mention late gadolinium enhancement, perfusion, coronary disease, valves, pericardium, thrombus, or segmental wall motion unless directly present in the metadata.
5) Treat the ACDC group/pattern as a dataset-derived phenotype descriptor, not as a complete clinical diagnosis.
6) Mandatory considerations (include if present in metadata):
    a) LV EDV/ESV, LV EF, LV stroke volume, and indexed LV volumes.
    b) RV EDV/ESV, RV EF, RV/LV volume ratio, and RV dilation/dysfunction flags.
    c) LV myocardial mass, LV mass index, wall thickness, hypertrophy flag, and mass-to-volume ratio.
    d) Stroke-volume mismatch and any rule-based ACDC phenotype descriptor.

DETERMINISTIC FINDINGS (already derived from segmentation — be consistent with these):
{findings_block}

METADATA (subject {subject_id}):
{metadata_json}

---

Write the FINDINGS section with the exact subsections above, followed by a one-line IMPRESSION.
"""

_REPORT_TEMPLATE_ABDOMEN = """You are a radiologist generating a synthetic abdominal CT report from segmentation-derived quantitative measurements.

Your job is to generate a FINDINGS section and one-line IMPRESSION using exactly the subsection structure below.

Rules (follow exactly):
1) Use ONLY the metadata and deterministic findings below. Do NOT hallucinate.
2) Any value marked "not assessed" must be stated as "not assessed".
3) Preserve exactly these FINDINGS subsections:
    a) SEGMENTATION COVERAGE AND ORGAN PRESENCE
    b) SOLID ORGAN SIZE AND RELATIVE VOLUME
    c) VASCULAR CALIBER AND ATTENUATION
4) Only mention absolute mL volumes, aortic diameter in mm, or HU attenuation when those fields are present in the metadata.
5) Do not invent focal lesions, inflammation, obstruction, stones, metastases, enhancement pattern, or surgical history.
6) Mandatory considerations (include if present in metadata):
    a) Organs present/absent and segmentation coverage.
    b) Liver, spleen, kidney, pancreas, gallbladder, bladder, and other organ volumes or voxel fractions.
    c) Liver/spleen ratio and renal asymmetry ratio.
    d) Aortic diameter and total kidney volume.
    e) Liver and spleen HU, and liver-minus-spleen HU.

DETERMINISTIC FINDINGS (already derived from segmentation — be consistent with these):
{findings_block}

METADATA (subject {subject_id}):
{metadata_json}

---

Write the FINDINGS section with the exact subsections above, followed by a one-line IMPRESSION.
"""

_REPORT_TEMPLATE_GENERIC = """You are a radiologist generating a synthetic clinical report from quantitative measurements.

Rules (follow exactly):
1) Use ONLY the metadata and deterministic findings below. Do NOT hallucinate.
2) Any value marked "not assessed" must be stated as "not assessed".
3) Describe abnormal/clinically significant observations first.
4) Do not mention imaging modalities or structures absent from the metadata.

DETERMINISTIC FINDINGS (already derived from segmentation — be consistent with these):
{findings_block}

METADATA (subject {subject_id}):
{metadata_json}

---

Write a FINDINGS section followed by a one-line IMPRESSION, using clinical language.
"""


def _build_prompt(meta: dict, domain: str = "brain") -> str:
    findings_block = ""
    try:
        from hsm_unet.report import ontology as _ontology
        findings_block = _render_findings(_ontology.get_ontology(domain).decompose(meta))
    except Exception:
        findings_block = ""

    subject_id = meta.get("case_id", "unknown")
    metadata_json = json.dumps(meta, indent=2, ensure_ascii=False)

    if domain == "brain":
        return _REPORT_TEMPLATE_BRAIN.format(
            example_findings=_EXAMPLE_FINDINGS_BRAIN,
            findings_block=findings_block or "(none derived)",
            data_block=_metadata_rows(meta),
            subject_id=subject_id,
            metadata_json=metadata_json,
        )
    if domain == "cardiac":
        return _REPORT_TEMPLATE_CARDIAC.format(
            findings_block=findings_block or "(none derived)",
            subject_id=subject_id,
            metadata_json=metadata_json,
        )
    if domain == "abdomen":
        return _REPORT_TEMPLATE_ABDOMEN.format(
            findings_block=findings_block or "(none derived)",
            subject_id=subject_id,
            metadata_json=metadata_json,
        )
    return _REPORT_TEMPLATE_GENERIC.format(
        findings_block=findings_block or "(none derived)",
        subject_id=subject_id,
        metadata_json=metadata_json,
    )


def _call_ollama(
    prompt: str, system: str, model: str, max_tokens: int, host: str,
    temperature: float = 0, seed: int = 13,
) -> dict:
    effective_max_tokens = max_tokens
    if "gpt-oss" in model.lower():
        effective_max_tokens = max(max_tokens, 1200)
        temperature = 0
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": temperature, "seed": seed,
            "num_predict": effective_max_tokens,
        },
    }
    request = urllib.request.Request(
        host.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=1200) as response:
        result = json.load(response)
    message = result.get("message") or {}
    report_text = message.get("content") or ""
    if not report_text.strip():
        reasoning = message.get("thinking") or message.get("reasoning") or ""
        raise RuntimeError(
            f"ollama returned empty report content for {model} "
            f"(reasoning_chars={len(reasoning)}, max_tokens={effective_max_tokens})"
        )
    return {
        "report_text": report_text,
        "input_tokens": result.get("prompt_eval_count", 0),
        "output_tokens": result.get("eval_count", 0),
    }


def generate_report(
    meta: dict,
    model: str = "llama3.1:70b",
    ollama_host: str = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
    max_tokens: int = 1024,
    temperature: float = 0,
    seed: int = 13,
    domain: str = "brain",
) -> dict:
    result = _call_ollama(
        _build_prompt(meta, domain=domain), _system_prompt(domain), model,
        max_tokens, ollama_host, temperature, seed,
    )
    return {
        **result,
        "model": model,
        "source": "llm",
        "temperature": temperature,
        "seed": seed,
    }


def _report_stem(report_result: dict) -> str:
    model = str(report_result.get("model", "unknown")).strip().lower()
    model = re.sub(r"[^a-z0-9]+", "_", model).strip("_") or "unknown"
    return f"radiology_report_{model}"


def save_report(
    report_result: dict, meta: dict, output_dir: str | Path
) -> dict[str, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = _report_stem(report_result)
    txt_path = out_dir / f"{stem}.txt"
    txt_path.write_text(report_result["report_text"], encoding="utf-8")

    json_payload = {
        "case_id": meta.get("case_id", "unknown"),
        "report": report_result["report_text"],
        "metadata": meta,
        "generation_info": {
            "temperature":   report_result["temperature"],
            "seed":          report_result["seed"],
            "model":         report_result["model"],
            "source":        report_result.get("source", "unknown"),
            "input_tokens":  report_result["input_tokens"],
            "output_tokens": report_result["output_tokens"],
        },
    }
    json_path = out_dir / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2, ensure_ascii=False)

    return {"txt": txt_path, "json": json_path}
