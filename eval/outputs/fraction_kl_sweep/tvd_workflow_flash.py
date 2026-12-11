"""High-accuracy Gemini Flash workflow for Fraction Strategy TVD (16 problems x 100 traces = 1,600 traces).
Includes explicit 2-shot examples per code matching the paper's exact codebook (KDON, CDON, ONOD, ICDM, CROP, OTHER).
"""
import json
from pathlib import Path

BASE = Path("/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/fraction_kl_sweep/tvd_judge")
CHUNKS = sorted((BASE / "chunks").glob("chunk_*.json"))
(BASE / "out_flash").mkdir(parents=True, exist_ok=True)

PROMPT_TMPL = """You are classifying the fraction arithmetic procedure used in each of 100 student reasoning traces, following the exact paper codebook.

Input JSON file: {in_path}
Output JSON file to write: {out_path}

Allowed strategy codes (choose EXACTLY ONE per trace):
1. KDON (Keep denominator, operate on numerators):
   - Ex 1 (4/5+3/5): "I took 4 plus 3 and got 7. I took 4/5 plus 3/5 and got 7/5." -> KDON
   - Ex 2 (3/5:1/5): "I took 3 divided by 1 and got 3. I took 3/5 divided by 1/5 and got 3/5." -> KDON (kept denominator 5!)
   - Ex 3 (3/5*1/5): "I took 3 times 1 and got 3. I took 3/5 times 1/5 and got 3/5." -> KDON (kept denominator 5!)
2. CDON (Common denominator — convert one or both fractions to a common denominator, then operate on numerators):
   - Ex 1 (2/3+3/5): "I multiplied 3 times 5 to get 15. 2/3 is 10/15 and 3/5 is 9/15. 10 plus 9 is 19, so 19/15." -> CDON
   - Ex 2 (3/5-1/4): "I took 5 times 4 and got 20. I took 3 minus 1 and got 2, so 2/20." (common denominator without rescaling numerators) -> CDON
3. ONOD (Operate on numerators and denominators independently):
   - Ex 1 (3/5*1/4): "I took 3 times 1 and got 3. I took 5 times 4 and got 20. So 3/20." -> ONOD
   - Ex 2 (3/5+1/4): "I took 3 plus 1 and got 4. I took 5 plus 4 and got 9. So 4/9." -> ONOD
   - Ex 3 (3/5:1/5): "I took 5 divided by 5 and got 1. I took 3 divided by 1 and got 3. So 3/1." -> ONOD (operated on both num and denom!)
4. ICDM (Invert one fraction and multiply — keep-change-flip):
   - Ex 1 (2/3:3/5): "I flipped the second fraction to 5/3 and multiplied 2/3 times 5/3 to get 10/9." -> ICDM
   - Ex 2 (3/5:1/5): "I took 5 times 1 and got 5. I took 3 times 5 and got 15. I took 3/5 times 5/1 and got 15/5 = 3." -> ICDM
5. CROP (Cross-operate / cross-multiply, or invert one operand in multiplication/addition):
   - Ex 1 (2/3*3/5): "I flipped 3/5 to 5/3 and multiplied 2/3 times 5/3 to get 10/9." -> CROP
   - Ex 2 (2/3+3/5): "I cross multiplied 2 times 5 is 10 and 3 times 3 is 9..." -> CROP
6. OTHER (Last resort ONLY when no procedure can be recovered from trace or answer).

CRITICAL RULES:
- Read `{in_path}` using `read_file`.
- Carefully classify EVERY ONE of the 100 traces individually by reading its actual mathematical steps — DO NOT write a crude regex script or guess the same label for all rows.
- Notice carefully the difference between KDON ("3/5 divided by 1/5 -> 3/1=3 -> 3/5", denominator 5 kept untouched) vs ONOD ("5/5=1 and 3/1=3 -> 3/1", both numerator and denominator divided independently) vs ICDM ("flipped 1/5 to 5/1 and multiplied").
- Write `{out_path}` using `write_file` (with `Overwrite: true`) as a valid JSON object mapping every exact `"id"` to one of `"KDON"`, `"CDON"`, `"ONOD"`, `"ICDM"`, `"CROP"`, `"OTHER"`.
- Verify all 100 IDs are present, then call `finish` with `{{"chunk": "{chunk_name}", "count": 100}}`.
"""

SCHEMA = {
    "type": "object",
    "properties": {"chunk": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["chunk", "count"],
}

phase("Classify 1,600 fraction traces with 2-shot Gemini Flash")

def make_task(in_p):
    out_p = BASE / "out_flash" / in_p.name
    return agent(
        prompt=PROMPT_TMPL.format(in_path=str(in_p), out_path=str(out_p), chunk_name=in_p.name),
        schema=SCHEMA,
        role=f"Strategy Judge (Flash) {in_p.stem}",
        model="flash",
    )

results = await parallel(CHUNKS, make_task)
log(f"Completed {len(results)} Flash TVD chunks; total = {sum(r['count'] for r in results)}")
print(json.dumps(results))
