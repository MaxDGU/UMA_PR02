"""2-shot Gemini Flash workflow for Strategy TVD on frac_uma_ansonly_to_traces_kl0p5 (16 problems x 100 samples)."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "tvd_judge" / "uma_ansonly_to_traces_kl0p5"
CHUNKS = sorted((BASE / "chunks").glob("chunk_*.json"))
(BASE / "out_flash").mkdir(parents=True, exist_ok=True)

PROMPT_TMPL = """You are classifying the fraction arithmetic procedure used in each of 100 student responses, following the exact paper codebook.

Input JSON file: {in_path}
Output JSON file to write: {out_path}

Allowed strategy codes (choose EXACTLY ONE per response):
1. KDON (Keep denominator, operate on numerators — e.g. 4/5+3/5=7/5, 3/5:1/5=3/5, 3/5*1/5=3/5)
2. CDON (Common denominator — convert to a common denominator and operate on numerators — e.g. 2/3+3/5=19/15, 3/5-1/4=7/20 or 2/20)
3. ONOD (Operate on numerators and denominators independently — e.g. 3/5*1/4=3/20, 3/5+1/4=4/9, 3/5:1/5=3/1)
4. ICDM (Invert one fraction and multiply — keep-change-flip — e.g. 2/3:3/5=10/9, 3/5:1/5=15/5=3)
5. CROP (Cross-operate / cross-multiply, or invert one operand in multiplication/addition — e.g. 2/3*3/5=10/9)
6. OTHER (Last resort when no procedure can be recovered from trace or answer).

Note: Prefer explicit procedural evidence in the trace; when a response gives only a final answer (e.g. "My answer is 6/15"), infer the closest listed strategy from the problem-answer relationship (matching the paper codebook: e.g., 2/3*3/5 -> 6/15 is ONOD; 2/3+3/5 -> 5/8 is ONOD; 2/3+3/5 -> 19/15 is CDON; 3/5+1/5 -> 4/5 is KDON; 2/3:3/5 -> 10/9 is ICDM; 3/5:1/5 -> 3/5 is KDON; 3/5:1/5 -> 3/1 is ONOD; etc.).

CRITICAL RULES:
- Read `{in_path}` using `read_file`.
- Classify EVERY ONE of the 100 responses individually.
- Write `{out_path}` using `write_file` (with `Overwrite: true`) as a valid JSON object mapping every exact `"id"` to one of `"KDON"`, `"CDON"`, `"ONOD"`, `"ICDM"`, `"CROP"`, `"OTHER"`.
- Verify all 100 IDs are present, then call `finish` with `{{"chunk": "{chunk_name}", "count": 100}}`.
"""

SCHEMA = {
    "type": "object",
    "properties": {"chunk": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["chunk", "count"],
}

phase("Classify 1,600 fraction responses (UMA answers -> Human traces, beta=0.50) with Gemini Flash")

def make_task(in_p):
    out_p = BASE / "out_flash" / in_p.name
    return agent(
        prompt=PROMPT_TMPL.format(in_path=str(in_p), out_path=str(out_p), chunk_name=in_p.name),
        schema=SCHEMA,
        role=f"TVD Judge (Flash) {in_p.stem}",
        model="flash",
    )

results = await parallel(CHUNKS, make_task)
log(f"Completed {len(results)} chunks; total = {sum(r['count'] for r in results)}")
print(json.dumps(results))
