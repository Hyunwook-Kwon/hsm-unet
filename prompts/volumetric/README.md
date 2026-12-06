# Volumetric report prompts

These UTF-8 plain-text files mirror the shipped code, which is the source of truth. System-prompt files intentionally have no added terminal newline.

| Files | Builder |
| --- | --- |
| `generation_system_{brain,cardiac,abdomen}.txt` | `hsm_unet.report.llm_reporter._system_prompt(domain)` |
| `generation_user_{brain,cardiac,abdomen}.txt` | `llm_reporter._build_prompt`, using the corresponding `_REPORT_TEMPLATE_*` |
| `brain_example_findings.txt` | `_EXAMPLE_FINDINGS_BRAIN`, inserted verbatim into the brain user template |
| `generation_system_generic.txt`, `generation_user_generic.txt` | Generic-domain fallback in the same builders |
| `judge_claims_system.txt`, `judge_claims_user.txt` | `scripts/report/volumetric/judge_claims.py`: `_SYS`, `build_prompt` |
| `judge_rubric_system.txt` | `_SYS` in each domain's `judge_rubric_*.py` |
| `judge_rubric_{brain,cardiac,abdomen}_user.txt` | Each domain's `build_prompt` and `rubric` |

Generation substitutes `{subject_id}` and indented `{metadata_json}` from the input metadata. `{findings_block}` is `_render_findings(ontology.get_ontology(domain).decompose(meta))`, or `(none derived)` when empty. Brain additionally substitutes `{data_block}` from `_metadata_rows` and `{example_findings}` from the separate example file.

Claim judging substitutes flattened `{full_facts}`, newline-separated zero-based `[i] fact` lines for `{indexed_key_facts}`, and `{report}`. Rubric judging substitutes newline-separated `- fact` lines for `{bulleted_facts}`, `{report}`, and the selected `{tol_pct}`. The JSON examples in judge files are literal text, not additional substitution fields. The rubric tolerance defaults to 15 percent.

No generated case reports or case metadata are included.
