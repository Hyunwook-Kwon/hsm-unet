from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Finding:
    name: str
    present: bool | None
    grade: str | None = None
    evidence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "finding": self.name,
            "present": self.present,
            "grade": self.grade,
            "evidence": self.evidence,
        }


@dataclass
class DomainOntology:
    domain: str
    finding_rules: Callable[[dict], list[Finding]]
    impression: Callable[[list[Finding], dict], str]

    def decompose(self, meta: dict) -> dict:
        findings = self.finding_rules(meta or {})
        return {
            "domain": self.domain,
            "findings": [f.as_dict() for f in findings],
            "impression": self.impression(findings, meta or {}),
        }


def _num(meta: dict, *keys, default=None):
    for k in keys:
        v = meta.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return default


def _ml(mm3) -> float | None:
    return None if mm3 is None else float(mm3) / 1000.0

def _vasari_bin(ratio) -> str | None:
    if ratio is None:
        return None
    p = float(ratio) * 100.0
    if p <= 0:
        return "none"
    if p < 5:
        return "<5%"
    if p <= 33:
        return "6-33%"
    if p <= 67:
        return "34-67%"
    if p <= 95:
        return "68-95%"
    return ">95%"


def brain_findings(meta: dict) -> list[Finding]:
    out: list[Finding] = []
    vols = meta.get("tumor_volume_mm3", {}) or {}
    wt = vols.get("WT")
    enh = meta.get("enhancement_ratio")
    nec = meta.get("necrosis_ratio")
    ede = meta.get("edema_ratio")
    mls = meta.get("midline_shift_mm")

    has_tumor = bool(meta.get("qc", {}).get("has_tumor", (wt or 0) > 0))
    out.append(Finding("tumor_present", has_tumor, evidence={"WT_mL": _ml(wt)}))

    if enh is not None:
        out.append(Finding("enhancing_tumor", _vasari_bin(enh) != "none",
                           _vasari_bin(enh), {"ET/WT": enh, "scale": "VASARI proportion"}))
    if nec is not None:
        out.append(Finding("central_necrosis", _vasari_bin(nec) != "none",
                           _vasari_bin(nec), {"NC/TC": nec, "scale": "VASARI proportion"}))
    if ede is not None:
        out.append(Finding("peritumoral_edema", _vasari_bin(ede) != "none",
                           _vasari_bin(ede), {"ED/WT": ede, "scale": "VASARI proportion"}))

    if mls is None:
        out.append(Finding("midline_shift", None, evidence={"mm": None}))
    else:
        sev = "significant" if abs(mls) >= 5 else "mild" if abs(mls) >= 3 else "none"
        side = "left-to-right" if mls > 0 else "right-to-left" if mls < 0 else "midline"
        out.append(Finding("midline_shift", abs(mls) >= 3, sev,
                           {"mm": round(mls, 2), "direction": side,
                            "level": meta.get("level_max_shift")}))

    n_les = meta.get("multifocality_count")
    out.append(Finding("multifocal", meta.get("is_multifocal"),
                       evidence={"n_lesions": n_les}))
    ecm = meta.get("edema_crosses_midline")
    out.append(Finding("cross_midline_extension", ecm,
                       evidence={"edema_left_ratio": meta.get("edema_left_ratio")}))

    for concept, key in (("ventricular_compression", "ventricle_compression"),
                         ("hydrocephalus", "hydrocephalus"),
                         ("brainstem_involvement", "brainstem_involved"),
                         ("deep_structure_involvement", "deep_structure_involved")):
        if key in meta:
            out.append(Finding(concept, bool(meta.get(key)), evidence={key: meta.get(key)}))
    return out


def brain_impression(findings: list[Finding], meta: dict) -> str:
    f = {x.name: x for x in findings}
    if not (f.get("tumor_present") and f["tumor_present"].present):
        return "No tumor identified. Clinical correlation recommended."
    bits = []
    enh = f.get("enhancing_tumor")
    if enh and enh.present:
        bits.append(f"{enh.grade} enhancing component")
    nec = f.get("central_necrosis")
    if nec and nec.present:
        bits.append(f"{nec.grade} central necrosis")
    ede = f.get("peritumoral_edema")
    if ede and ede.present:
        bits.append(f"{ede.grade} peritumoral edema")
    mls = f.get("midline_shift")
    if mls and mls.present:
        bits.append(f"{mls.grade} midline shift")
    pattern = "; ".join(bits) if bits else "an intra-axial mass"
    return f"Imaging pattern consistent with a high-grade glioma: {pattern}."


ORGAN_NORMAL_ML = {
    "liver": (1000, 1800), "spleen": (50, 300),
    "left_kidney": (110, 200), "right_kidney": (110, 200),
    "pancreas": (40, 120), "gallbladder": (20, 70), "bladder": (100, 500),
}
_ABD_REF = "adult normal, literature-approx"


def abdomen_findings(meta: dict) -> list[Finding]:
    out: list[Finding] = []
    vols = meta.get("organ_volume_mL", {}) or {}

    def vol(name):
        return vols.get(name)

    for organ, (lo, hi) in ORGAN_NORMAL_ML.items():
        v = vol(organ)
        if not v:
            continue
        if v > hi:
            concept = {"liver": "hepatomegaly", "spleen": "splenomegaly",
                       "gallbladder": "gallbladder_distension",
                       "bladder": "bladder_distension"}.get(organ, f"{organ}_enlargement")
            out.append(Finding(concept, True, "enlarged", {f"{organ}_mL": round(v, 1), "P95": hi, "ref": _ABD_REF}))
        elif v < lo:
            concept = {"pancreas": "pancreatic_atrophy"}.get(organ, f"{organ}_atrophy")
            out.append(Finding(concept, True, "atrophic", {f"{organ}_mL": round(v, 1), "P5": lo, "ref": _ABD_REF}))

    lk, rk = vol("left_kidney"), vol("right_kidney")
    if lk and rk:
        asym = abs(lk - rk) / max(lk, rk)
        out.append(Finding("renal_asymmetry", asym > 0.2,
                           "asymmetric" if asym > 0.2 else "symmetric",
                           {"L_mL": round(lk, 1), "R_mL": round(rk, 1), "ratio": round(asym, 2)}))

    disp = meta.get("organ_displacement", {}) or {}
    for organ, d in disp.items():
        if isinstance(d, (int, float)) and d > 0:
            out.append(Finding("organ_displacement", True, organ, {"mm": round(float(d), 1)}))

    shapes = meta.get("organ_shape", {}) or {}
    for organ, s in shapes.items():
        s = s or {}
        flat, elong = s.get("flatness"), s.get("elongation")
        if isinstance(flat, (int, float)) and flat < 0.3:
            out.append(Finding("abnormal_morphology", True, organ,
                               {"flatness": round(flat, 2), "elongation": elong}))

    lsr = _num(meta, "liver_spleen_volume_ratio")
    if lsr is not None:
        out.append(Finding("low_liver_spleen_ratio", lsr < 2.5,
                           "low" if lsr < 2.5 else "normal",
                           {"liver/spleen": lsr, "ref": "Kwon 2021 (cutoff approx)"}))

    lhu = _num(meta, "liver_mean_HU")
    lshu = _num(meta, "liver_minus_spleen_HU")
    if lhu is not None or lshu is not None:
        steat = bool((lhu is not None and lhu < 40) or (lshu is not None and lshu < -10))
        out.append(Finding("hepatic_steatosis", steat, "fatty" if steat else "normal",
                           {"liver_HU": lhu, "liver_minus_spleen_HU": lshu, "ref": "Graffy 2019 (HU<40)"}))

    ao = _num(meta, "aorta_max_diameter_mm")
    if ao is not None:
        out.append(Finding("aortic_aneurysm", ao > 30.0,
                           "aneurysmal" if ao > 30.0 else "normal",
                           {"aorta_mm": ao, "ref": "standard AAA >=30mm"}))

    tkv = _num(meta, "total_kidney_volume_mL")
    if tkv is not None and tkv > 0:
        out.append(Finding("enlarged_total_kidney_volume", tkv > 500,
                           "enlarged" if tkv > 500 else "normal",
                           {"TKV_mL": tkv, "ref": "Mayo htTKV (operating cutoff)"}))

    for organ in ("spleen", "gallbladder", "left_kidney", "right_kidney"):
        if organ in (meta.get("organs_absent") or []):
            out.append(Finding(f"absent_{organ}", True, "absent", {}))
    return out


def abdomen_impression(findings: list[Finding], meta: dict) -> str:
    present = [x for x in findings if x.present]
    if not present:
        return "Abdominal organs are within normal limits for size and morphology."
    names = ", ".join(sorted({x.name.replace("_", " ") for x in present}))
    return f"Abnormal abdominal findings: {names}."


def _ef(edv, esv):
    if edv and esv is not None and edv > 0:
        return (edv - esv) / edv * 100.0
    return None


def cardiac_findings(meta: dict) -> list[Finding]:
    out: list[Finding] = []
    lv_edv = _num(meta, "LV_EDV_mL")
    lv_esv = _num(meta, "LV_ESV_mL")
    rv_edv = _num(meta, "RV_EDV_mL")
    rv_esv = _num(meta, "RV_ESV_mL")
    lv_mass = _num(meta, "LV_mass_g")
    wall = _num(meta, "wall_thickness_mm")

    lvef = _num(meta, "LV_EF") or _ef(lv_edv, lv_esv)
    rvef = _num(meta, "RV_EF") or _ef(rv_edv, rv_esv)

    if lvef is not None:
        if lvef >= 50:
            g = "normal"
        elif lvef >= 40:
            g = "mildly reduced (HFmrEF)"
        elif lvef >= 30:
            g = "reduced (HFrEF)"
        else:
            g = "severely reduced"
        ev = {"LVEF_%": round(lvef, 1), "ref": "ESC2021/AHA2022 HF guideline"}
        out.append(Finding("reduced_lv_ef", lvef < 50, g, ev))
        out.append(Finding("reduced_systolic_function", lvef < 50, g, ev))
    if rvef is not None:
        out.append(Finding("reduced_rv_ef", rvef < 45,
                           "reduced" if rvef < 45 else "normal", {"RVEF_%": round(rvef, 1)}))

    if lv_edv is not None:
        out.append(Finding("lv_dilatation", lv_edv > 200,
                           "dilated" if lv_edv > 200 else "normal", {"LVEDV_mL": round(lv_edv, 1)}))
    if rv_edv is not None:
        out.append(Finding("rv_dilatation", rv_edv > 210,
                           "dilated" if rv_edv > 210 else "normal", {"RVEDV_mL": round(rv_edv, 1)}))

    if lv_mass is not None:
        out.append(Finding("increased_lv_mass", lv_mass > 200,
                           "increased" if lv_mass > 200 else "normal", {"LV_mass_g": round(lv_mass, 1)}))
    if wall is not None:
        out.append(Finding("myocardial_hypertrophy", wall > 12,
                           "hypertrophy" if wall > 12 else "normal", {"wall_mm": round(wall, 1)}))

    sv = _num(meta, "stroke_volume_mL")
    if sv is None and lv_edv is not None and lv_esv is not None:
        sv = lv_edv - lv_esv
    if sv is not None:
        out.append(Finding("stroke_volume", sv > 0, evidence={"SV_mL": round(sv, 1)}))

    mvr = _num(meta, "lv_mass_to_volume")
    if mvr is not None:
        out.append(Finding("concentric_remodeling", mvr > 1.1,
                           "concentric" if mvr > 1.1 else "normal",
                           {"mass/volume": mvr, "ref": "Maceira 2006 (normal ~0.8)"}))
    rvlv = _num(meta, "rv_lv_edv_ratio")
    if rvlv is not None:
        out.append(Finding("rv_lv_edv_ratio", None, "value",
                           {"value": rvlv, "note": "descriptive; UKB RV/LV ~1.05, no binary cutoff"}))
    svm = _num(meta, "sv_mismatch_ratio")
    if svm is not None:
        out.append(Finding("sv_mismatch_ratio", None, "value",
                           {"value": svm, "note": "consistency check, not a diagnosis"}))
    sph = _num(meta, "lv_sphericity_index")
    if sph is not None:
        out.append(Finding("lv_sphericity_index", None, "exploratory",
                           {"value": sph, "note": "own formula; not comparable to Maceira scale"}))
    for concept, key in (("lv_dilatation", "lv_dilated_indexed"),
                         ("rv_dilatation", "rv_dilated_indexed"),
                         ("increased_lv_mass", "lv_hypertrophy_indexed")):
        if key in meta and meta[key] is not None:
            out.append(Finding(concept + "_indexed", bool(meta[key]),
                               "abnormal" if meta[key] else "normal", {key: meta[key]}))
    pat = meta.get("acdc_pattern")
    if pat:
        out.append(Finding("pattern_suggestion", None, pat,
                           {"pattern": pat, "note": "descriptive, rule-based; not a validated diagnosis"}))
    return out


def cardiac_impression(findings: list[Finding], meta: dict) -> str:
    pat = meta.get("acdc_pattern")
    labels = {
        "DCM": "Dilated cardiomyopathy pattern: LV dilatation with reduced systolic function.",
        "HCM": "Hypertrophic pattern: increased LV mass/wall thickness with preserved EF.",
        "MINF": "Systolic dysfunction (prior infarction pattern): reduced LVEF without dilatation.",
        "RV": "Right ventricular abnormality: RV dysfunction/dilatation.",
        "NOR": "Cardiac chamber size and systolic function within normal limits.",
    }
    if pat in labels:
        ef = next((x for x in findings if x.name == "reduced_lv_ef"), None)
        suffix = f" LVEF {ef.evidence.get('LVEF_%')}%." if (ef and ef.evidence.get("LVEF_%") is not None) else ""
        return labels[pat] + suffix
    f = {x.name: x for x in findings}
    ef = f.get("reduced_lv_ef")
    if ef and ef.present:
        return f"{ef.grade.capitalize()} reduction in LV systolic function."
    return "Cardiac chamber size and systolic function within normal limits."


DOMAIN_ONTOLOGIES: dict[str, DomainOntology] = {
    "brain": DomainOntology("brain", brain_findings, brain_impression),
    "abdomen": DomainOntology("abdomen", abdomen_findings, abdomen_impression),
    "cardiac": DomainOntology("cardiac", cardiac_findings, cardiac_impression),
}


def get_ontology(domain: str) -> DomainOntology:
    if domain not in DOMAIN_ONTOLOGIES:
        raise KeyError(f"No ontology for domain '{domain}'. "
                       f"Known: {sorted(DOMAIN_ONTOLOGIES)}")
    return DOMAIN_ONTOLOGIES[domain]
