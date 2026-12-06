# Spine report prompts

These UTF-8 plain-text files contain exactly the corresponding strings in `scripts/report/spine/report_ollama.py`, without an added trailing newline:

| File | Code constant | Message |
| --- | --- | --- |
| `generation_system.txt` | `GENERATION_SYSTEM` | Generation system message |
| `rubric_system.txt` | `RUBRIC_SYSTEM` | Rubric judge system message |
| `rubric_user.txt` | `RUBRIC_USER_TEMPLATE` | Rubric judge user template |
| `claim_system.txt` | `CLAIM_SYSTEM` | Claim judge system message |
| `claim_user.txt` | `CLAIM_USER_TEMPLATE` | Claim judge user template |

User templates use Python `string.Template` placeholders: `$facts` is the bulleted deterministic source facts; `$source` is the flattened complete reference evidence; `$indexed_facts` is the indexed deterministic source facts; `$report` is the generated report. Substitution inserts these values without changing the surrounding instruction text. Generation receives the evidence JSON, display precision, and required section names as its user message.

The code constants are the runtime prompts; these files are their inspectable, exact-text copies. Both evidence conditions are judged against reference-mask evidence.
