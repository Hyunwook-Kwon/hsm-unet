"""Judge individual claims against deterministic volumetric source evidence."""
from __future__ import annotations

from judge_common import call_json, parser, run_cases


def source_facts(domain: str, m: dict) -> list[str]:
    f = []
    if domain == "brain":
        v = m.get("tumor_volume_mL") or {}
        for k in ("WT","TC","ET","NC","ED"):
            if isinstance(v.get(k),(int,float)): f.append(f"{k} volume = {v[k]} mL")
        ext = m.get("tumor_extent_cm") or {}
        if ext.get("max_cm"): f.append(f"lesion extent = {ext.get('axis0_cm')} x {ext.get('axis1_cm')} x {ext.get('axis2_cm')} cm")
        for k,lab in (("enhancement_ratio","enhancing fraction of WT"),("necrosis_ratio","necrotic fraction of TC"),("edema_ratio","edema fraction of WT")):
            if isinstance(m.get(k),(int,float)): f.append(f"{lab} = {round(m[k]*100,1)}%")
        f.append("mass effect / ventricular status / midline shift = not assessed")
    elif domain == "cardiac":
        for k,lab in (("LV_EDV_mL","LV EDV"),("LV_ESV_mL","LV ESV"),("LV_EF","LV EF (%)"),
                      ("RV_EDV_mL","RV EDV"),("RV_ESV_mL","RV ESV"),("RV_EF","RV EF (%)"),
                      ("LV_mass_g","LV myocardial mass (g)"),("LVEDVi","LVEDVi"),("RVEDVi","RVEDVi"),
                      ("LV_mass_index","LV mass index")):
            if isinstance(m.get(k),(int,float)): f.append(f"{lab} = {m[k]}")
        ph = m.get("acdc_pattern") or m.get("acdc_group")
        if ph: f.append(f"ACDC phenotype = {ph}")
    elif domain == "abdomen":
        ov = m.get("organ_volume_mL") or {}
        for k in ("liver","spleen","left_kidney","right_kidney","pancreas"):
            if isinstance(ov.get(k),(int,float)): f.append(f"{k} volume = {ov[k]} mL")
        if m.get("total_kidney_volume_mL"): f.append(f"total kidney volume = {m['total_kidney_volume_mL']} mL")
        if m.get("aorta_max_diameter_mm"): f.append(f"aorta max diameter = {m['aorta_max_diameter_mm']} mm")
        for k,lab in (("liver_mean_HU","liver mean HU"),("spleen_mean_HU","spleen mean HU"),("liver_minus_spleen_HU","liver-minus-spleen HU")):
            if isinstance(m.get(k),(int,float)): f.append(f"{lab} = {m[k]}")
        if m.get("organs_present"): f.append("organs present: " + ", ".join(m["organs_present"]))
    return f

_DROP_KEYS = {"case_id","domain","label_meaning","qc","source_image","source_label",
              "metadata_source","ref_sex","spacing_mm","voxel_volume_mm3","tumor_volume_mm3"}

def full_source(m: dict) -> str:
    lines = []
    def emit(prefix, val):
        if isinstance(val, dict):
            for k2, v2 in val.items():
                emit(f"{prefix}.{k2}" if prefix else str(k2), v2)
        elif isinstance(val, list):
            lines.append(f"{prefix} = {', '.join(map(str, val))}")
        else:
            lines.append(f"{prefix} = {val}")
    for k, v in m.items():
        if k in _DROP_KEYS: continue
        emit(k, v)
    return "\n".join(lines)

_SYS = ("You are a strict radiology report fact-checker. You compare a generated REPORT "
        "against a list of deterministic SOURCE facts. Output ONLY valid JSON, no prose.")

def build_prompt(full_facts: str, key_facts: list[str], report: str) -> str:
    kl = "\n".join(f"[{i}] {x}" for i, x in enumerate(key_facts))
    return (
        f"SOURCE MEASUREMENTS (full ground-truth metadata; treat every value here as true):\n{full_facts}\n\n"
        f"KEY FACTS (indexed; judge omission against THESE only):\n{kl}\n\n"
        f"REPORT:\n{report}\n\n"
        "Task:\n"
        "1) Extract each distinct factual claim in REPORT and label each as one of: "
        "\"supported\" (consistent with SOURCE MEASUREMENTS), \"distorted\" (contradicts SOURCE "
        "MEASUREMENTS, e.g. wrong value), or \"unsupported\" (not derivable from SOURCE MEASUREMENTS).\n"
        "2) From KEY FACTS, list indices omitted (not stated) in REPORT.\n"
        "Respond with ONLY valid JSON, no markdown, no commentary:\n"
        "{\"claims\":[{\"text\":\"...\",\"label\":\"supported|distorted|unsupported\"}],\"omitted_indices\":[<int>,...]}"
    )


def judge(host, model, domain, meta, report, seed=13):
    facts = source_facts(domain, meta)
    prompt = build_prompt(full_source(meta), facts, report)
    verdict = call_json(host, model, _SYS, prompt, 8000, seed, "claims")
    if verdict is None:
        return None
    claims = verdict.get("claims") or []
    labels = [str(c.get("label", "")).lower() for c in claims]
    sup = labels.count("supported")
    dis = labels.count("distorted")
    uns = labels.count("unsupported")
    total = sup + dis + uns
    n_source = len(facts)
    n_omitted = min(len(set(verdict.get("omitted_indices") or [])), n_source)
    precision = sup / total if total else None
    recall = (n_source - n_omitted) / n_source if n_source else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall and precision + recall > 0 else 0.0
    return {**verdict, "supported": sup, "distorted": dis, "unsupported": uns,
            "n_source": n_source, "omitted": n_omitted,
            "precision": precision, "recall": recall, "f1": f1}


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--domain", required=True, choices=["brain", "cardiac", "abdomen"])
    a = p.parse_args(argv)
    run_cases(a, lambda meta, report: judge(a.ollama_host, a.judge_model, a.domain, meta, report, a.seed))


if __name__ == "__main__":
    main()
