"""Judge brain reports with the source-conditioned radiology rubric."""
from __future__ import annotations

from judge_common import call_json, parser, run_cases


_SYS = ("You are a medical report evaluator. Judge ONLY whether the synthetic report "
        "is consistent with the SOURCE FACTS. Do NOT judge whether the source facts are "
        "clinically correct. Output ONLY valid JSON, no prose.")

def brain_facts(m: dict) -> list[str]:
    f = []
    tv = m.get("tumor_volume_mm3") or {}
    qc = m.get("qc") or {}
    f.append(f"tumor_present = {bool(qc.get('has_tumor', bool(tv)))}")
    for k in ["WT", "TC", "ET", "NC", "ED"]:
        if tv.get(k) is not None:
            f.append(f"{k}_volume_mm3 = {round(float(tv[k]), 1)}")
    for k in ["enhancement_ratio", "necrosis_ratio", "edema_ratio"]:
        if m.get(k) is not None:
            f.append(f"{k} = {round(float(m[k]), 4)}")
    if m.get("anatomical_location"):
        f.append(f"anatomical_location = {m['anatomical_location']}")
    ms = m.get("midline_shift_mm")
    f.append(f"midline_shift_mm = {'not assessed' if ms is None else round(float(ms), 1)}")
    return f

def rubric(tol_pct: int) -> str:
    return f"""A numeric value (volume, ratio, or shift) counts as correctly reflected if it is within +/-{tol_pct}% of the SOURCE value; rounding and paraphrase are acceptable.
Score each fidelity axis in [0,1] (higher is better): finding, severity, anatomical, clinical_plausibility.
Count each error type (integer): unsupported_finding, omission, contradiction.
Report denominators: n_source_key_fields (count of SOURCE FACTS lines), n_report_claims (distinct factual claims in the report).
Set critical_error (true/false) and error_type one of: false_negative, false_positive, laterality_inversion, severity_inversion, midline_missed, location_error, none.
Axis definitions (brain MRI):
 finding = tumor presence and WT/TC/ET/NC/ED volumes correctly reflected (within tolerance).
 severity = enhancement/necrosis/edema ratios and midline-shift magnitude preserved (within tolerance).
 anatomical = anatomical location/laterality correct.
 clinical_plausibility = sentences read as natural radiology prose.
Return JSON only with exactly this shape:
{{"fidelity":{{"finding":0.0,"severity":0.0,"anatomical":0.0,"clinical_plausibility":0.0}},"errors":{{"unsupported_finding":0,"omission":0,"contradiction":0}},"denominators":{{"n_source_key_fields":0,"n_report_claims":0}},"critical_error":false,"error_type":"none","reason":"..."}}"""

def build_prompt(facts, report, tol_pct):
    fl = "\n".join(f"- {x}" for x in facts)
    return f"SOURCE FACTS (treat as ground truth):\n{fl}\n\nSYNTHETIC REPORT:\n{report}\n\n{rubric(tol_pct)}"


def judge(host, model, facts, report, tol_pct, seed=13):
    return call_json(host, model, _SYS, build_prompt(facts, report, tol_pct), 4000, seed, "fidelity")


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--tolerance-pct", type=int, default=15)
    a = p.parse_args(argv)
    run_cases(a, lambda meta, report: judge(a.ollama_host, a.judge_model, brain_facts(meta), report, a.tolerance_pct, a.seed))


if __name__ == "__main__":
    main()
