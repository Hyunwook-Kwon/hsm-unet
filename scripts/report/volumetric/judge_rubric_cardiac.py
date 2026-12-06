"""Judge cardiac reports with the source-conditioned radiology rubric."""
from __future__ import annotations

from judge_common import call_json, parser, run_cases


_SYS = ("You are a medical report evaluator. Judge ONLY whether the synthetic report "
        "is consistent with the SOURCE FACTS. Do NOT judge whether the source facts are "
        "clinically correct. Output ONLY valid JSON, no prose.")

def _num(m, k):
    v = m.get(k)
    return None if v is None else round(float(v), 2)

def cardiac_facts(m: dict) -> list[str]:
    f = []
    for k in ["LV_EDV_mL", "LV_ESV_mL", "LV_SV_mL", "RV_EDV_mL", "RV_ESV_mL",
              "RV_SV_mL", "LV_mass_g", "LVEDVi", "LVESVi", "RVEDVi", "LV_mass_index"]:
        v = _num(m, k)
        if v is not None:
            f.append(f"{k} = {v}")
    for k in ["LV_EF", "RV_EF"]:
        v = _num(m, k)
        if v is not None:
            f.append(f"{k}_pct = {v}")
    pheno = m.get("acdc_group") or m.get("acdc_pattern")
    if pheno:
        f.append(f"acdc_phenotype = {pheno}")
    for k in ["lv_dilated_indexed", "rv_dilated_indexed", "lv_hypertrophy_indexed"]:
        if m.get(k) is not None:
            f.append(f"{k} = {bool(m[k])}")
    rvef = m.get("RV_EF")
    ratio = m.get("rv_lv_edv_ratio")
    ab_rv = (rvef is not None and float(rvef) < 40) or (ratio is not None and float(ratio) > 1.5)
    f.append(f"abnormal_RV = {ab_rv}")
    return f

def rubric(tol_pct: int) -> str:
    return (
        f"A numeric value counts as correctly reflected if it is within +/-{tol_pct}% of the source value "
        f"(or the correct qualitative band for EF/phenotype).\n"
        "Score each fidelity axis in [0,1] (higher is better): finding, severity, anatomical, clinical_plausibility.\n"
        "Count each error type (integer): unsupported_finding, omission, contradiction.\n"
        "Report denominators: n_source_key_fields (count of SOURCE FACTS lines), "
        "n_report_claims (distinct factual claims in the report).\n"
        "Set critical_error (true/false) and error_type one of: "
        "ef_severity_inversion, phenotype_inversion, chamber_confusion, false_negative, none.\n"
        "Axis definitions (cardiac MRI / ACDC):\n"
        " finding = LV/RV EDV/ESV/SV, LV myocardial mass and indexed values correctly reflected (within tolerance).\n"
        " severity = LV_EF/RV_EF magnitudes and abnormal bands preserved, and ACDC phenotype (NOR/MINF/DCM/HCM/abnormal-RV) consistent.\n"
        " anatomical = chambers attributed correctly (no RV/MYO/LV confusion or swap).\n"
        " clinical_plausibility = sentences read as natural cardiac MRI radiology prose.\n"
        "Critical errors: ef_severity_inversion = low EF reported as normal (or vice versa); "
        "phenotype_inversion = phenotype flipped (e.g. DCM<->HCM); "
        "chamber_confusion = RV and LV values swapped; "
        "false_negative = an abnormal_RV=true case reported as normal RV.\n"
        "Return JSON only with exactly this shape:\n"
        '{"fidelity":{"finding":0.0,"severity":0.0,"anatomical":0.0,"clinical_plausibility":0.0},'
        '"errors":{"unsupported_finding":0,"omission":0,"contradiction":0},'
        '"denominators":{"n_source_key_fields":0,"n_report_claims":0},'
        '"critical_error":false,"error_type":null,"reason":"..."}'
    )

def build_prompt(facts, report, tol_pct):
    fl = "\n".join(f"- {x}" for x in facts)
    return f"SOURCE FACTS (treat as ground truth):\n{fl}\n\nSYNTHETIC REPORT:\n{report}\n\n{rubric(tol_pct)}"


def judge(host, model, facts, report, tol_pct, seed=13):
    return call_json(host, model, _SYS, build_prompt(facts, report, tol_pct), 4000, seed, "fidelity")


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--tolerance-pct", type=int, default=15)
    a = p.parse_args(argv)
    run_cases(a, lambda meta, report: judge(a.ollama_host, a.judge_model, cardiac_facts(meta), report, a.tolerance_pct, a.seed))


if __name__ == "__main__":
    main()
