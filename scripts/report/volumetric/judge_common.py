from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from hsm_unet.report.llm_reporter import _call_ollama


def call(host, model, system, prompt, max_tokens, seed=13):
    return _call_ollama(prompt, system, model, max_tokens, host, temperature=0, seed=seed)["report_text"]


def parse_json(text):
    if not text:
        return None
    text = text.replace("```json", "").replace("```", "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def call_json(host, model, system, prompt, max_tokens, seed, required_key):
    for _ in range(2):
        verdict = parse_json(call(host, model, system, prompt, max_tokens, seed))
        if isinstance(verdict, dict) and required_key in verdict:
            return verdict
    return None


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--reports-dir", required=True, help="Directory containing case/report.txt")
    p.add_argument("--metadata-dir", required=True, help="Directory containing case/metadata.json; select the report's own or reference-mask evidence explicitly")
    p.add_argument("--output", required=True, help="Output JSON containing per-case judgments")
    p.add_argument("--judge-model", default="gpt-oss:120b")
    p.add_argument("--ollama-host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    p.add_argument("--temperature", type=float, choices=[0.0], default=0, help="Judges always run at temperature 0")
    p.add_argument("--seed", type=int, default=13, help="Ollama seed and case sampling seed")
    p.add_argument("--limit", type=int, default=0, help="0 judges all cases; otherwise sample this many")
    return p


def run_cases(args, judge_case):
    cases = sorted(p for p in Path(args.reports_dir).iterdir() if p.is_dir() and (p / "report.txt").exists())
    if args.limit:
        random.Random(args.seed).shuffle(cases)
        cases = cases[:args.limit]
    records = []
    for case in cases:
        metadata = Path(args.metadata_dir) / case.name / "metadata.json"
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        report = (case / "report.txt").read_text(encoding="utf-8")
        verdict = judge_case(meta, report)
        if verdict is None:
            raise RuntimeError(f"No valid JSON judgment for {case.name}")
        records.append({"case_id": case.name, **verdict})
    result = {
        "judge_model": args.judge_model, "temperature": args.temperature,
        "seed": args.seed, "reports_dir": args.reports_dir,
        "metadata_dir": args.metadata_dir, "per_case": records,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
