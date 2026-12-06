"""Generate and judge measurement-grounded lumbar-spine reports with an Ollama server.

Both reference-mask and predicted-mask reports are judged against reference-mask
facts. Outputs are per-report records, not aggregate manuscript tables.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

JUDGE_MODEL = "gpt-oss:120b"
GENERATOR_MODELS = ("llama3.1:70b", "medgemma:27b-it-q4_K_M")
SEED = 13
GENERATION_TOKENS = 1600
CLAIM_JUDGE_TOKENS = 16000
RUBRIC_JUDGE_TOKENS = 12000
OLLAMA_CONTEXT = 4096
NUMERIC_RELATIVE = 0.05
NUMERIC_FLOOR = 0.5
HTTP_ATTEMPTS = 5
JUDGE_ATTEMPTS = 2
PROGRESS_EVERY = 25
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
SOURCES = ("reference_mask", "predicted_mask")
SECTIONS = (
    "Study context",
    "Vertebral findings",
    "Disc findings",
    "Canal and posterior-element findings",
    "Quantitative measurements",
    "Traceability",
)
DISPLAY_PRECISION = {"mm": 1, "pixel": 1, "relative_height": 2, "area": 0}
NUMBER = re.compile(r"\d+(?:\.\d+)?")
LEVEL = re.compile(r"\bd([1-9])\b")
HEIGHT_BANDS = ("reduced", "preserved")
CANAL_BANDS = ("below 10 mm", "10 to <12 mm", "12 mm or more")
STATES = (("not assessed", "not_assessed"), ("absent", "absent"), ("present", "present"))
COUNT_FIELD = re.compile(r"discs[ _]with[ _]reduced[ _]relative[ _]height")
STRUCTURE_PATTERNS = (
    (r"\bvertebral bod(?:y|ies)\b", "vertebral_body"),
    (r"\bvertebrae?\b", "vertebra"),
    (r"\bintervertebral discs?\b", "intervertebral_disc"),
    (r"\bspinal canal\b", "spinal_canal"),
    (r"\bcanal\b", "spinal_canal"),
    (r"\bsacrum\b", "sacrum"),
    (r"\bposterior[- ]element[ _]a\b", "posterior_element_a"),
    (r"\bposterior[- ]element[ _]b\b", "posterior_element_b"),
)
CLAIM_SYSTEM = (
    "You are a strict radiology report fact-checker. You compare a generated REPORT "
    "against a list of deterministic SOURCE facts. Output ONLY valid JSON, no prose."
)
RUBRIC_SYSTEM = (
    "You are a medical report evaluator. Judge ONLY whether the synthetic report "
    "is consistent with the SOURCE FACTS. Do NOT judge whether the source facts are "
    "clinically correct. Output ONLY valid JSON, no prose."
)

GENERATION_SYSTEM = (
    'You are a spine-MRI report verbalization engine. Convert the supplied `evidence` object into'
    ' a concise, neutral, structured lumbar-spine summary.\n'
    '\n'
    '### Non-negotiable rules\n'
    '\n'
    '1. Use only fields, values, units, anatomical levels, categorical descriptors, and '
    'provenance states present in `evidence`.\n'
    '2. Never measure, recalculate, interpolate, normalize, convert units, or infer a value from '
    'another field.\n'
    '3. Preserve the exact anatomical level and laterality supplied by the evidence. Do not '
    'rename or reorder levels.\n'
    '4. Render an unavailable, invalid, or missing field exactly as `not assessed`.\n'
    '5. Do not infer stenosis, fracture, degeneration, nerve compression, malignancy, acuity, '
    'symptoms, prognosis, treatment, urgency, or follow-up.\n'
    '6. Do not convert a mask-derived descriptor into a clinical diagnosis. For example, '
    '`canal_narrowing_proxy` is not spinal stenosis unless that exact clinical field is present.\n'
    '7. Distinguish `reference_mask`, `predicted_mask`, and `external_validation` in the '
    'provenance line.\n'
    '8. If the evidence contains contradictory values, report the supplied conflict without '
    'resolving it and append: `Data inconsistency: source fields disagree.`\n'
    '9. If an evidence field has `availability=false`, do not report its value; write `not '
    'assessed` if that field is required by the requested section.\n'
    '10. Do not add normality statements. Absence of a supplied abnormality is not evidence of '
    'normal anatomy.\n'
    '11. Return only the requested report sections. Do not output analysis, reasoning, JSON, '
    'markdown tables, or an external disclaimer.\n'
    '\n'
    '### Required section order\n'
    '\n'
    '**Study context:** modality, sequence, anatomical coverage, acquisition metadata, and '
    'evidence provenance.\n'
    '\n'
    '**Vertebral findings:** for each supplied vertebral level, report only the supplied '
    'vertebral-body, alignment, height, segmentation, or descriptor fields.\n'
    '\n'
    '**Disc findings:** for each supplied disc level, report only the supplied disc mask, height,'
    ' morphology, area, volume, or descriptor fields.\n'
    '\n'
    '**Canal and posterior-element findings:** report only supplied canal, posterior-element, '
    'sacral, or mask-derived geometric measurements and descriptors.\n'
    '\n'
    '**Quantitative measurements:** list every available value with its supplied unit and '
    'anatomical level. Report unavailable required measurements as `not assessed`.\n'
    '\n'
    '**Traceability:** evidence identifier, source mask type, model or extraction version, and '
    'measurement version.'
)
CLAIM_USER_TEMPLATE = (
    'SOURCE MEASUREMENTS (full ground-truth metadata; treat every value here as true):\n'
    '$source\n'
    '\n'
    'KEY FACTS (indexed; judge omission against THESE only):\n'
    '$indexed_facts\n'
    '\n'
    'REPORT:\n'
    '$report\n'
    '\n'
    'Task:\n'
    '1) Extract each distinct factual claim in REPORT and label each as one of: "supported" '
    '(consistent with SOURCE MEASUREMENTS), "distorted" (contradicts SOURCE MEASUREMENTS, e.g. '
    'wrong value), or "unsupported" (not derivable from SOURCE MEASUREMENTS).\n'
    '2) From KEY FACTS, list indices omitted (not stated) in REPORT.\n'
    'Respond with ONLY valid JSON, no markdown, no commentary:\n'
    '{"claims":[{"text":"...","label":"supported|distorted|unsupported"}],"omitted_indices":[<int>,...]}'
)
RUBRIC_USER_TEMPLATE = (
    'SOURCE FACTS (treat as ground truth):\n'
    '$facts\n'
    '\n'
    'SYNTHETIC REPORT:\n'
    '$report\n'
    '\n'
    'A numeric value counts as correctly reflected if it is within +/-15% of the source value (or'
    ' the correct band for disc height and canal diameter).\n'
    'Score each fidelity axis in [0,1] (higher is better): finding, severity, anatomical, '
    'clinical_plausibility.\n'
    'Count each error type (integer): unsupported_finding, omission, contradiction.\n'
    'Report denominators: n_source_key_fields (count of SOURCE FACTS lines), n_report_claims '
    '(distinct factual claims in the report).\n'
    'Set critical_error (true/false) and error_type one of: structure_false_negative, '
    'level_count_error, level_misattribution, height_band_inversion, canal_band_inversion, none.\n'
    'Axis definitions (lumbar spine MRI, mid-sagittal slice):\n'
    ' finding = structure presence states, the number of assessed disc levels, structure areas, '
    'per-level disc mean and relative heights, and canal anteroposterior diameters correctly '
    'reflected.\n'
    ' severity = per-level disc height bands (reduced or preserved), the count of discs with '
    'reduced relative height, and canal anteroposterior bands (below 10 mm, 10 to <12 mm, 12 mm '
    'or more) preserved.\n'
    ' anatomical = structures and disc levels attributed correctly, with no disc, vertebra, '
    'canal, or sacrum confusion and no level shift.\n'
    ' clinical_plausibility = sentences read as natural spine MRI radiology prose.\n'
    'Critical errors: structure_false_negative = a source-present vertebra, disc, canal, or '
    'sacrum class reported absent or not assessed; level_count_error = the reported number of '
    'assessed disc levels differs from the source; level_misattribution = values reported under '
    'the wrong disc level; height_band_inversion = a disc level reported reduced when the source '
    'is preserved, or preserved when the source is reduced; canal_band_inversion = a canal level '
    'placed on the wrong side of the 10 mm threshold.\n'
    'Critical-error rules: omitting a source fact is an omission error and never by itself a '
    'critical error. level_count_error applies only when the report states or lists a number of '
    'disc levels different from the source (for example six levels when the source has five). '
    'canal_band_inversion applies only when the source value and the reported value fall on '
    'opposite sides of 10 mm (for example source 9.6 mm reported as 10.4 mm, or the reverse); a '
    'disagreement between 10 to <12 mm and 12 mm or more is a severity error but not critical. '
    "height_band_inversion applies when a level's reported band, or the band implied by its "
    'reported relative height with the 0.75 threshold, differs from the source band.\n'
    'Return JSON only with exactly this shape:\n'
    '{"fidelity":{"finding":0.0,"severity":0.0,"anatomical":0.0,"clinical_plausibility":0.0},"errors":{"unsupported_finding":0,"omission":0,"contradiction":0},"denominators":{"n_source_key_fields":0,"n_report_claims":0},"critical_error":false,"error_type":null,"reason":"..."}'
)

Json = dict[str, object]


@dataclass(frozen=True, slots=True)
class _Reply:
    content: str
    finish_reason: str


@dataclass(frozen=True, slots=True)
class _Ollama:
    host: str
    model: str
    context: int

    def chat(self, system: str, user: str, *, max_tokens: int) -> _Reply:
        body: Json = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0, "seed": SEED,
                        "num_predict": max_tokens, "num_ctx": self.context},
        }
        data = _post(f"{self.host.rstrip('/')}/api/chat", body)
        message = cast("Json", data.get("message") or {})
        reason = "length" if data.get("done_reason") == "length" else "stop"
        return _Reply(str(message.get("content") or ""), reason)


def _post(url: str, body: Json) -> Json:
    request = urllib.request.Request(  # noqa: S310
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(HTTP_ATTEMPTS):
        last = attempt == HTTP_ATTEMPTS - 1
        try:
            with urllib.request.urlopen(request, timeout=900) as response:  # noqa: S310
                payload = cast("Json", json.loads(response.read().decode()))
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUS or last:
                raise
        except (urllib.error.URLError, TimeoutError):
            if last:
                raise
        else:
            if "error" not in payload:
                return payload
            if last:
                raise RuntimeError(str(payload["error"]))
        time.sleep(2 ** (attempt + 1))
    message = f"retries exhausted for {url}"
    raise RuntimeError(message)


def _slug(model: str) -> str:
    return model.rsplit("/", 1)[-1].replace(":", "-")


def _load(path: Path) -> Json:
    return cast("Json", json.loads(path.read_text()))


def _save(path: Path, payload: Json) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _generator_input(evidence: Json) -> str:
    payload = {
        "evidence": evidence,
        "display_precision": DISPLAY_PRECISION,
        "required_sections": list(SECTIONS),
    }
    return json.dumps(payload, indent=2)


def _report_path(root: Path, model_slug: str, evidence: Path) -> Path:
    dataset, split = evidence.parent.parent.name, evidence.parent.name
    return root / "reports" / model_slug / dataset / split / evidence.name


def _run_all(task: Callable[[Path], None], items: list[Path], workers: int, label: str) -> None:
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(task, item): item for item in items}
        for done, future in enumerate(futures, start=1):
            error = future.exception()
            if error is not None:
                failures.append(f"{futures[future].name}: {error!r}")
            if done % PROGRESS_EVERY == 0 or done == len(futures):
                _ = sys.stdout.write(
                    f"{label}: {done}/{len(futures)} done, {len(failures)} failed\n"
                )
                _ = sys.stdout.flush()
    for failure in failures:
        _ = sys.stdout.write(f"FAILED {failure}\n")
    if failures:
        raise RuntimeError(f"{len(failures)} {label} requests failed")


def _candidates(root: Path, datasets: list[str], sources: list[str]) -> list[Path]:
    return sorted(path for dataset in datasets
                  for path in (root / "evidence" / dataset).glob("*/*.json")
                  if any(path.name.endswith(f"__{source}.json") for source in sources))


def _generate(args: argparse.Namespace) -> None:
    root: Path = args.root
    candidates = _candidates(root, args.datasets, args.sources)
    if not candidates:
        raise ValueError("no matching evidence files found")
    _save(root / "prompts" / "generator_system.json",
          {"system": GENERATION_SYSTEM, "sections": list(SECTIONS)})
    for model in args.models:
        model_slug = _slug(model)
        client = _Ollama(args.ollama_host, model, args.ollama_context)
        todo = [path for path in candidates if not _report_path(root, model_slug, path).exists()]
        todo = todo[: args.limit] if args.limit else todo

        def run(path: Path) -> None:
            reply = client.chat(GENERATION_SYSTEM, _generator_input(_load(path)),
                                max_tokens=GENERATION_TOKENS)
            record: Json = {
                "evidence_path": str(path.relative_to(root)),
                "model": model,
                "temperature": 0,
                "seed": SEED,
                "max_tokens": GENERATION_TOKENS,
                "ollama_context": args.ollama_context,
                "report": reply.content,
                "finish_reason": reply.finish_reason,
            }
            _save(_report_path(root, model_slug, path), record)

        _run_all(run, todo, args.workers, f"generate {model_slug}")


def _unit(evidence: Json) -> str:
    study = cast("Json", evidence["study"])
    return "px" if study["distance_unit"] == "pixel" else "mm"


def _readable(value: object) -> str:
    return str(value).replace("not_assessed", "not assessed")


def _structure_facts(entry: Json, unit: str) -> list[str]:
    name = str(entry["label_name"]).replace("_", " ")
    descriptors = cast("Json", entry["descriptors"])
    facts = [f"{name} segmentation state = {_readable(descriptors['segmentation_state'])}"]
    for key, value in cast("Json", entry["measurements"]).items():
        if key.startswith("total_area"):
            facts.append(f"{name} total area = {value} {unit}^2")
    return facts


def _disc_facts(evidence: Json, unit: str) -> list[str]:
    disc_class = cast("Json", evidence["disc_class"])
    counts = cast("Json", disc_class["descriptors"])
    facts = _structure_facts(disc_class, unit)
    facts.append(f"disc levels assessed = {counts['disc_levels_assessed']}")
    reduced = counts["discs_with_reduced_relative_height"]
    facts.append(f"discs with reduced relative height = {reduced}")
    for disc in cast("list[Json]", evidence["discs"]):
        measurements = cast("Json", disc["measurements"])
        descriptors = cast("Json", disc["descriptors"])
        level = disc["level"]
        facts.append(f"{level} disc mean height = {measurements[f'mean_height_{unit}']} {unit}")
        facts.append(f"{level} disc relative height = {_readable(measurements['relative_height'])}")
        facts.append(f"{level} disc height band = {_readable(descriptors['height_band'])}")
    return facts


def _canal_facts(evidence: Json, unit: str) -> list[str]:
    canal = cast("Json", evidence["canal"])
    if "label_name" not in canal:
        return ["spinal canal = not assessed"]
    facts = _structure_facts(canal, unit)
    measurements = cast("Json", canal["measurements"])
    descriptors = cast("Json", canal["descriptors"])
    if "narrowest_anteroposterior_diameter_mm" in measurements:
        narrowest = measurements["narrowest_anteroposterior_diameter_mm"]
        facts.append(f"narrowest canal AP diameter = {narrowest} mm")
        facts.append(f"narrowest canal AP band = {descriptors['narrowest_ap_band']}")
    for level in cast("list[Json]", canal.get("levels") or []):
        value = cast("Json", level["measurements"])["anteroposterior_diameter_mm"]
        if level["available"]:
            band = cast("Json", level["descriptors"])["ap_band"]
            facts.append(f"{level['level']} canal AP diameter = {value} mm")
            facts.append(f"{level['level']} canal AP band = {band}")
        else:
            facts.append(f"{level['level']} canal AP diameter = not assessed")
    return facts


def _key_facts(evidence: Json) -> list[str]:
    unit = _unit(evidence)
    facts: list[str] = []
    for entry in cast("list[Json]", evidence["vertebrae"]):
        facts += _structure_facts(entry, unit)
    facts += _disc_facts(evidence, unit)
    facts += _canal_facts(evidence, unit)
    for group in ("posterior_elements", "sacrum"):
        for entry in cast("list[Json]", evidence.get(group) or []):
            facts += _structure_facts(entry, unit)
    return facts


def _full_source(evidence: Json) -> str:
    lines: list[str] = []

    def emit(prefix: str, value: object) -> None:
        if isinstance(value, dict):
            for key, inner in cast("Json", value).items():
                emit(f"{prefix}.{key}" if prefix else key, inner)
        elif isinstance(value, list):
            items = cast("list[object]", value)
            if items and all(isinstance(item, dict) for item in items):
                for index, item in enumerate(items):
                    emit(f"{prefix}[{index}]", item)
            else:
                lines.append(f"{prefix} = {', '.join(map(str, items))}")
        else:
            lines.append(f"{prefix} = {value}")

    emit("", evidence)
    return "\n".join(lines)


def _claim_prompt(evidence: Json, report: str) -> str:
    indexed = "\n".join(f"[{index}] {fact}" for index, fact in enumerate(_key_facts(evidence)))
    return Template(CLAIM_USER_TEMPLATE).substitute(
        source=_full_source(evidence), indexed_facts=indexed, report=report
    )


def _rubric_prompt(evidence: Json, report: str) -> str:
    facts = "\n".join(f"- {fact}" for fact in _key_facts(evidence))
    return Template(RUBRIC_USER_TEMPLATE).substitute(facts=facts, report=report)


def _parse_json(text: str) -> Json | None:
    cleaned = text.replace("```json", "").replace("```", "")
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        return cast("Json", json.loads(cleaned[start : end + 1]))
    except json.JSONDecodeError:
        return None


def _reference_evidence(root: Path, report: Json) -> Path:
    path = root / str(report["evidence_path"])
    return path.with_name(path.name.replace("predicted_mask", "reference_mask"))


def _judge(args: argparse.Namespace) -> None:
    root: Path = args.root
    generator = _slug(args.generator)
    base = root / "reports" / generator
    reports = sorted(path for path in base.glob("*/*/*.json")
                     if any(path.name.endswith(f"__{source}.json") for source in args.sources))
    if not reports:
        raise ValueError("no matching report files found")
    output = root / f"judge_{args.kind}" / generator

    def pending(path: Path) -> bool:
        target = output / path.relative_to(base)
        return not target.exists() or _load(target).get("parsed") is None

    todo = [path for path in reports if pending(path)]
    todo = todo[: args.limit] if args.limit else todo
    client = _Ollama(args.ollama_host, args.judge_model, args.ollama_context)
    required = "claims" if args.kind == "claims" else "fidelity"
    system = CLAIM_SYSTEM if args.kind == "claims" else RUBRIC_SYSTEM
    tokens = CLAIM_JUDGE_TOKENS if args.kind == "claims" else RUBRIC_JUDGE_TOKENS
    build = _claim_prompt if args.kind == "claims" else _rubric_prompt

    def run(path: Path) -> None:
        report = _load(path)
        target_path = _reference_evidence(root, report)
        target = _load(target_path)
        text = str(report["report"])
        prompt = build(target, text)
        parsed: Json | None = None
        reply = _Reply("", "")
        for _ in range(JUDGE_ATTEMPTS):
            reply = client.chat(system, prompt, max_tokens=tokens)
            parsed = _parse_json(reply.content)
            if parsed is not None and required in parsed:
                break
            parsed = None
        own = _load(root / str(report["evidence_path"]))
        correct, total = _categorical_checks(text, own)
        record: Json = {
            "report_path": str(path.relative_to(root)),
            "target_evidence": str(target_path.relative_to(root)),
            "judge_model": args.judge_model,
            "temperature": 0,
            "ollama_context": args.ollama_context,
            "n_key_facts": len(_key_facts(target)),
            "parsed": parsed,
            "raw": reply.content,
            "finish_reason": reply.finish_reason,
            "deterministic": {
                "numeric_agreement": _numeric_agreement(text, own),
                "numeric_agreement_vs_reference": _numeric_agreement(text, target),
                "categorical_correct": correct,
                "categorical_checks": total,
                "format_compliance": _format_ok(text),
                "empty": not text.strip(),
                "truncated": report.get("finish_reason") == "length",
            },
        }
        if args.kind == "claims":
            record["claim_scores"] = _claim_row(record)
        _save(output / path.relative_to(base), record)
        if parsed is None:
            raise ValueError(f"{path.name}: judge did not return a parseable {args.kind} verdict")

    _run_all(run, todo, args.workers, f"judge {args.kind} {generator}")


def _numbers(text: str) -> list[float]:
    return [float(match.group()) for match in NUMBER.finditer(text)]


def _numeric_agreement(report: str, evidence: Json) -> float:
    allowed = _numbers(json.dumps(evidence))
    stated = _numbers(report)
    if not stated:
        return 1.0
    matched = sum(
        any(
            abs(value - source) <= max(NUMERIC_FLOOR, NUMERIC_RELATIVE * source)
            for source in allowed
        )
        for value in stated
    )
    return matched / len(stated)


def _expected_bands(evidence: Json) -> dict[str, dict[str, str]]:
    bands: dict[str, dict[str, str]] = {}
    for disc in cast("list[Json]", evidence["discs"]):
        number = LEVEL.search(str(disc["level"]).lower())
        if number:
            height = str(cast("Json", disc["descriptors"])["height_band"])
            bands.setdefault(number.group(1), {})["height"] = height
    canal = cast("Json", evidence["canal"])
    for level in cast("list[Json]", canal.get("levels") or []):
        number = LEVEL.search(str(level["level"]).lower())
        if number and level["available"]:
            band = str(cast("Json", level["descriptors"])["ap_band"])
            bands.setdefault(number.group(1), {})["canal"] = band
    return bands


def _expected_states(evidence: Json) -> dict[str, str]:
    entries = [*cast("list[Json]", evidence["vertebrae"]), cast("Json", evidence["disc_class"])]
    for group in ("posterior_elements", "sacrum"):
        entries += cast("list[Json]", evidence.get(group) or [])
    canal = cast("Json", evidence["canal"])
    states = {"spinal_canal": str(cast("Json", canal["descriptors"])["segmentation_state"])}
    for entry in entries:
        states[str(entry["label_name"])] = str(
            cast("Json", entry["descriptors"])["segmentation_state"]
        )
    return states


def _narrowest_band(evidence: Json) -> str | None:
    canal = cast("Json", evidence["canal"])
    band = cast("Json", canal["descriptors"]).get("narrowest_ap_band")
    return None if band is None else str(band)


def _is_heading(line: str) -> bool:
    bare = line.strip("*#: ").strip()
    return any(bare == section.lower() for section in SECTIONS)


def _stated(line: str, options: tuple[str, ...]) -> str | None:
    found = [option for option in options if option in line]
    return found[0] if len(found) == 1 else None


def _level_checks(line: str, expected: dict[str, str]) -> list[bool]:
    checks: list[bool] = []
    for kind, options in (("height", HEIGHT_BANDS), ("canal", CANAL_BANDS)):
        stated = _stated(line, options)
        if stated is not None and kind in expected:
            checks.append(stated == expected[kind])
    return checks


def _structure_checks(line: str, expected: str, narrowest: str | None) -> list[bool]:
    checks: list[bool] = []
    state = next((value for word, value in STATES if word in line), None)
    if state is not None:
        checks.append(state == expected)
    canal = _stated(line, CANAL_BANDS)
    if canal is not None and narrowest is not None:
        checks.append(canal == narrowest)
    return checks


def _line_context(line: str, states: dict[str, str]) -> tuple[str, str] | None:
    levels = set(LEVEL.findall(line))
    named = {name for pattern, name in STRUCTURE_PATTERNS if re.search(pattern, line)}
    if len(levels) == 1:
        return ("level", levels.pop())
    if len(named) == 1 and next(iter(named)) in states:
        return ("structure", named.pop())
    return None


def _categorical_checks(report: str, evidence: Json) -> tuple[int, int]:
    bands = _expected_bands(evidence)
    states = _expected_states(evidence)
    narrowest = _narrowest_band(evidence)
    checks: list[bool] = []
    context: tuple[str, str] | None = None
    for raw in report.lower().splitlines():
        line = COUNT_FIELD.sub("disc count field", raw.strip())
        if _is_heading(line):
            context = None
            continue
        context = _line_context(line, states) or context
        if context is None:
            continue
        kind, key = context
        if kind == "level":
            checks += _level_checks(line, bands.get(key, {}))
        else:
            canal_narrowest = narrowest if key == "spinal_canal" else None
            checks += _structure_checks(line, states[key], canal_narrowest)
    return sum(checks), len(checks)


def _format_ok(report: str) -> bool:
    lowered = report.lower()
    return all(section.lower() in lowered for section in SECTIONS)


def _claim_row(row: Json) -> dict[str, float] | None:
    parsed = cast("Json | None", row["parsed"])
    if parsed is None:
        return None
    claims = cast("list[Json]", parsed.get("claims") or [])
    labels = [str(claim.get("label", "")).lower() for claim in claims]
    supported = labels.count("supported")
    distorted = labels.count("distorted")
    unsupported = labels.count("unsupported")
    n_source = cast("int", row["n_key_facts"])
    omitted = min(len(set(cast("list[int]", parsed.get("omitted_indices") or []))), n_source)
    judged = supported + distorted + unsupported
    precision = supported / judged if judged else 0.0
    recall = (n_source - omitted) / n_source if n_source else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "distorted": distorted,
        "unsupported": unsupported,
        "omitted": omitted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate one report per evidence file and model")
    _ = generate.add_argument("--models", nargs="+", default=list(GENERATOR_MODELS))
    _ = generate.add_argument("--datasets", nargs="+", choices=("aiss_sagittal", "spider"),
                              default=["aiss_sagittal", "spider"])
    judge = commands.add_parser("judge", help="Judge reports against reference-mask evidence")
    _ = judge.add_argument("--kind", choices=("claims", "rubric"), default="rubric")
    _ = judge.add_argument("--generator", required=True, help="Generator model ID or output slug")
    _ = judge.add_argument("--judge-model", default=JUDGE_MODEL)
    for command in (generate, judge):
        _ = command.add_argument("--root", type=Path, required=True,
                                 help="Run directory containing evidence/, reports/, and judge outputs")
        _ = command.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
        _ = command.add_argument("--ollama-host",
                                 default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
        _ = command.add_argument("--ollama-context", type=int, default=OLLAMA_CONTEXT)
        _ = command.add_argument("--limit", type=int, default=0)
        _ = command.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.ollama_context < 1 or args.limit < 0:
        parser.error("workers and context must be positive; limit must be non-negative")
    handlers = {"generate": _generate, "judge": _judge}
    handlers[args.command](args)


if __name__ == "__main__":
    main()
