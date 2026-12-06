"""Judge abdomen reports with the source-conditioned radiology rubric."""
from __future__ import annotations

from judge_common import call_json, parser, run_cases


KEY_ORGANS = ["liver", "spleen", "left_kidney", "right_kidney", "pancreas", "aorta",
              "stomach", "gallbladder", "bladder"]

_SYS = ("You are a medical report evaluator. Judge ONLY whether the synthetic report "
        "is consistent with the SOURCE FACTS. Do NOT judge whether the source facts are "
        "clinically correct. Output ONLY valid JSON, no prose.")

def abdomen_facts(m: dict) -> list[str]:
    f = []
    pres = m.get("organs_present") or []
    absent = m.get("organs_absent") or []
    f.append("organs_present = " + ", ".join(sorted(pres)))
    f.append("organs_absent = " + (", ".join(sorted(absent)) if absent else "none"))
    vol = m.get("organ_volume_mL") or {}
    for o in KEY_ORGANS:
        if vol.get(o) is not None:
            f.append(f"{o}_volume_mL = {round(float(vol[o]), 1)}")
    if m.get("total_kidney_volume_mL") is not None:
        f.append(f"total_kidney_volume_mL = {round(float(m['total_kidney_volume_mL']), 1)}")
    if m.get("aorta_max_diameter_mm") is not None:
        f.append(f"aorta_max_diameter_mm = {round(float(m['aorta_max_diameter_mm']), 1)}")
    for k in ["liver_mean_HU", "spleen_mean_HU", "liver_minus_spleen_HU"]:
        if m.get(k) is not None:
            f.append(f"{k} = {round(float(m[k]), 1)}")
    if m.get("liver_spleen_volume_ratio") is not None:
        f.append(f"liver_spleen_volume_ratio = {round(float(m['liver_spleen_volume_ratio']), 2)}")
    return f

def rubric(tol_pct: int) -> str:
    return (
        f"A numeric value counts as correctly reflected if it is within +/-{tol_pct}% of the source value "
        f"(or the correct qualitative band for HU/diameter).\n"
        "Score each fidelity axis in [0,1] (higher is better): finding, severity, anatomical, clinical_plausibility.\n"
        "Count each error type (integer): unsupported_finding, omission, contradiction.\n"
        "Report denominators: n_source_key_fields (count of SOURCE FACTS lines), "
        "n_report_claims (distinct factual claims in the report).\n"
        "Set critical_error (true/false) and error_type one of: "
        "organ_false_negative, organ_swap, hu_severity_inversion, aorta_diam_gross_error, none.\n"
        "Axis definitions (abdomen CT / AMOS22):\n"
        " finding = organ presence/coverage, solid-organ and total-kidney volumes, aorta max diameter, liver/spleen mean HU correctly reflected (within tolerance).\n"
        " severity = HU-based bands (low liver HU = steatosis), aorta diameter band (aneurysm threshold ~30mm), liver-minus-spleen HU sign/magnitude preserved.\n"
        " anatomical = organs attributed correctly (no liver/spleen/kidney/aorta confusion or mislabel).\n"
        " clinical_plausibility = sentences read as natural abdominal CT radiology prose.\n"
        "Critical errors: organ_false_negative = a present organ reported absent; "
        "organ_swap = organ identities swapped (e.g. liver<->spleen); "
        "hu_severity_inversion = HU-based severity flipped; "
        "aorta_diam_gross_error = aorta diameter crosses aneurysm threshold in the wrong direction.\n"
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
    run_cases(a, lambda meta, report: judge(a.ollama_host, a.judge_model, abdomen_facts(meta), report, a.tolerance_pct, a.seed))


if __name__ == "__main__":
    main()
