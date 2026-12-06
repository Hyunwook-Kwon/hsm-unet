from __future__ import annotations

import json
import os
import re
from pathlib import Path

from hsm_unet.report import llm_reporter, ontology


def add_generation_arguments(parser, max_tokens=700):
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mask-source", choices=["reference", "predicted"], required=True)
    parser.add_argument("--model", default="llama3.1:70b")
    parser.add_argument("--ollama-host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-tokens", type=int, default=max_tokens)


def model_slug(model):
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def output_root(args):
    return Path(args.out_dir) / model_slug(args.model) / args.mask_source


def write_case(args, domain, case, meta):
    decomp = ontology.get_ontology(domain).decompose(meta)
    result = llm_reporter.generate_report(
        meta, model=args.model, ollama_host=args.ollama_host,
        max_tokens=args.max_tokens, temperature=args.temperature,
        seed=args.seed, domain=domain,
    )
    out = output_root(args) / case
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "findings.json").write_text(json.dumps(decomp, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.txt").write_text(result["report_text"], encoding="utf-8")
    info = {k: v for k, v in result.items() if k != "report_text"}
    info.update(domain=domain, mask_source=args.mask_source, max_tokens=args.max_tokens)
    (out / "generation.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{case} -> {out}", flush=True)
