"""Gemini Flash workflow for all pending Table 4 Strategy TVD arms (2 fraction beta=0 + 7 decimal arms).
Runs one arm at a time (12-16 parallel Flash chunks per arm) and skips already-completed output files.
Note: uses top-level await for the Antigravity run_workflow orchestrator.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tvd_judge"

FRAC_PROMPT = """You are classifying the fraction arithmetic procedure used in each of 100 student responses, following the exact paper codebook.

Input JSON file: {in_path}
Output JSON file to write: {out_path}

Allowed strategy codes (choose EXACTLY ONE per response):
1. KDON (Keep denominator, operate on numerators — e.g. 4/5+3/5=7/5, 3/5:1/5=3/5, 3/5*1/5=3/5)
2. CDON (Common denominator — convert to a common denominator and operate on numerators — e.g. 2/3+3/5=19/15, 3/5-1/4=7/20 or 2/20)
3. ONOD (Operate on numerators and denominators independently — e.g. 3/5*1/4=3/20, 3/5+1/4=4/9, 3/5:1/5=3/1)
4. ICDM (Invert one fraction and multiply — keep-change-flip — e.g. 2/3:3/5=10/9, 3/5:1/5=15/5=3)
5. CROP (Cross-operate / cross-multiply, or invert one operand in multiplication/addition — e.g. 2/3*3/5=10/9)
6. OTHER (Last resort when no procedure can be recovered from trace or answer).

Note: Prefer explicit procedural evidence in the trace; when a response gives only a final answer (e.g. "My answer is 6/15"), infer the closest listed strategy from the problem-answer relationship.

CRITICAL RULES:
- Read `{in_path}` using `read_file`.
- Classify EVERY ONE of the 100 responses individually.
- Write `{out_path}` using `write_file` (with `Overwrite: true`) as a valid JSON object mapping every exact `"id"` to one of `"KDON"`, `"CDON"`, `"ONOD"`, `"ICDM"`, `"CROP"`, `"OTHER"`.
- Verify all 100 IDs are present, then call `finish` with `{{"chunk": "{chunk_name}", "count": 100}}`.
"""

DEC_PROMPT = """You are detecting the two human-coded decimal-strategy flags in each of 100 student responses, following the exact paper codebook (Braithwaite et al., 2022). Recover the procedure described in the trace; do not judge whether the answer is correct. Treat the two flags independently.

Input JSON file: {in_path}
Output JSON file to write: {out_path}

Two independent cues:
- Addition-style (AS) evidence: aligning decimal points, padding with zeros for decimal alignment, or bringing the answer decimal straight down from aligned operands.
- Multiplication-style (M) evidence: ignoring or removing decimal points, aligning rightmost digits, operating on whole-number digit strings, or placing the answer decimal by counting decimal places.

Map the two flags to EXACTLY ONE 4-way strategy code:
- "AS"   (addition-style evidence only)
- "M"    (multiplication-style evidence only)
- "BOTH" (both AS and M cues occur)
- "O"    (neither — procedure is absent, unclear, or guessed)

Rules from the paper prompt:
- Prefer explicit procedural language in the trace.
- When the trace is terse or contains only an equation or answer (e.g. "My answer is 0.672"), use the final answer as supporting evidence for the likely cue, but do not let answer-based evidence override a clear procedure.
- If the trace explicitly says the student guessed or used no procedure, output "O".
- In multiplication traces, ordinary alignment/addition of partial products is NOT AS evidence unless the original decimal operands themselves are aligned by decimal point.
- Ignore tentative approaches the student later rejects. Do not use correctness as a strategy label.

CRITICAL RULES:
- Read `{in_path}` using `read_file`.
- Classify EVERY ONE of the 100 responses individually.
- Write `{out_path}` using `write_file` (with `Overwrite: true`) as a valid JSON object mapping every exact `"id"` to one of `"AS"`, `"M"`, `"BOTH"`, `"O"`.
- Verify all 100 IDs are present, then call `finish` with `{{"chunk": "{chunk_name}", "count": 100}}`.
"""

SCHEMA = {
    "type": "object",
    "properties": {"chunk": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["chunk", "count"],
}

ARMS = [
    # Start with the 5 tuned-KL decimal arms + 2 fraction beta=0 arms + 2 decimal beta=0 arms
    ("dec_s2_traces_ep5_kl0p13", DEC_PROMPT),
    ("dec_s2_ansonly_ep5_kl0p13", DEC_PROMPT),
    ("dec_direct_traces", DEC_PROMPT),
    ("dec_direct_answers", DEC_PROMPT),
    ("dec_s1_uma_traces", DEC_PROMPT),
    ("frac_s2_traces_ep5_kl0", FRAC_PROMPT),
    ("frac_s2_ansonly_ep5_kl0", FRAC_PROMPT),
    ("dec_s2_traces_ep5_kl0", DEC_PROMPT),
    ("dec_s2_ansonly_ep5_kl0", DEC_PROMPT),
]

summary = {}
for arm_name, tmpl in ARMS:
    phase(f"TVD Judge (Flash): {arm_name}")
    arm_dir = ROOT / arm_name
    out_dir = arm_dir / "out_flash"
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = sorted((arm_dir / "chunks").glob("chunk_*.json"))
    todo = [c for c in chunks if not (out_dir / c.name).exists()]
    if not todo:
        log(f"{arm_name}: all {len(chunks)} chunks already done.")
        summary[arm_name] = len(chunks) * 100
        continue

    def make_task(in_p, _tmpl=tmpl, _out_dir=out_dir, _arm=arm_name):
        out_p = _out_dir / in_p.name
        return agent(
            prompt=_tmpl.format(in_path=str(in_p), out_path=str(out_p), chunk_name=in_p.name),
            schema=SCHEMA,
            role=f"TVD {_arm} {in_p.stem}",
            model="flash",
        )

    res = await parallel(todo, make_task)
    tot = sum(r["count"] for r in res) + (len(chunks) - len(todo)) * 100
    log(f"{arm_name}: completed {len(todo)} new chunks (total {tot} items).")
    summary[arm_name] = tot

print(json.dumps(summary, indent=2))
