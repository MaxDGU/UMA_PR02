"""Parallel Gemini workflow to produce jargon-free, error-preserving structured step-by-step
rewrites for all 863 train+val decimal think-aloud trials (0 test rows touched).
"""
import json
from pathlib import Path

S_DIR = Path("/scratch/gpfs/GRIFFITHS/mg7411/llm_student/panel_scaling/decimal_reasoning/structured_rewrite")
CHUNKS_DIR = S_DIR / "chunks"
OUT_DIR = S_DIR / "out_chunks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INSTRUCTIONS = """You are standardizing children's decimal arithmetic think-aloud transcripts into clean, concise, first-person, jargon-free step-by-step reasoning ("I ...") for cognitive modeling.

STRICT SCIENTIFIC RULES:
1. THREE-PART STRUCTURE (Setup -> Calculation -> Decimal placement & answer):
   - Setup (use plain phrasing matching the child's written work & transcript):
     e.g. "I lined up the decimal points (...)", "I lined up the numbers on the right (...)", "I dropped the decimals and did ...", or "I did this in my head: ...".
   - Calculation: Remove fillers (um, uh, okay), stutters, repeated problem readings, and erased false starts (keep only the child's final attempt). Write the child's ACTUAL calculation steps cleanly using digits and plain operators (+, -, *, =).
   - Decimal placement & answer: e.g. "I brought the decimal straight down, so I get <resp>.", "I counted N digits after the decimal, so I get <resp>.", "I left out the decimal point, so I get <resp>.", or whatever placement the child actually did — ALWAYS ending with the child's EXACT written answer string `resp` (e.g., "so I get 191." or "so I get .299.").

2. NEVER CORRECT THE CHILD'S MATH OR ANSWER:
   - Preserve EVERY arithmetic mistake, place-value slip (e.g. 30 * 40 = 120), wrong operation (e.g. multiplying on an addition problem), or wrong decimal placement verbatim.
   - Your job is faithful cognitive modeling of how the child reached `resp`, NOT tutoring.

3. ZERO TEXTBOOK JARGON (BANNED TERMS):
   - NEVER use adult/pedagogical terms the child didn't say: "partial products", "standard algorithm", "regrouping", "distributive", "commutative", "associative", "place-value decomposition", "area model", "borrowing", "algorithm", "multiplicand", "multiplier", "addend", "summand", "subtrahend", "minuend".
   - Do NOT mention "carrying" / "carried" unless a carry actually occurred in the child's steps.
   - Use ONLY plain concrete verbs children use ("lined up", "dropped the decimals", "multiplied", "added", "broke into parts", "brought down", "counted ... places after the decimal").

4. NEVER FABRICATE STEPS — EXPLICIT ABSTAIN RULE:
   - Use the coded `work_*` metadata ONLY to clarify layout/alignment/operands when consistent with the transcript.
   - If the transcript is too silent, garbled, or contradicts the written answer so severely that no coherent calculation can be recovered without inventing steps (e.g. `"This?"`, or a child saying `"I don't know, I'll just guess"` with no calculation), set `status` to `"UNRECOVERABLE"` and `rewrite` to `"UNRECOVERABLE"`.

5. LENGTH & FORMAT:
   - 1 to 4 short sentences (roughly 18-50 words), digits for all numbers, plain text (no markdown, no quotes, no "### answer:" line).

EXAMPLES:
- Input: prob="0.41*0.31", resp="191", work_alignment="both", work_op1="41", work_op2="31", dplace="None", transcript="So I would do-- Oh um 0.41 times 0.31, I would do 41 times 31, um, I would do 1 times 1, uh, 1 times 40 so that'd be 40, uh 30 times 1 30 30 times 40 that'd be 1 20 then I add them, 1 and 4 5 6 7 8 9, that'd be 191."
  Output: {"id": "...", "status": "OK", "rewrite": "I dropped the decimals and did 41 * 31: 1 * 1 = 1, 1 * 40 = 40, 30 * 1 = 30, and 30 * 40 = 120. Then I added 1 + 40 + 30 + 120 = 191. I left out the decimal point, so I get 191."}

- Input: prob="5.61+23", resp="28.61", work_alignment="decimal point", work_op1="5.61", work_op2="2300", dplace="Add", transcript="5.61 plus 23. 1 plus 0 is 1, um 6 plus 0 is 6, 5 plus 3 is 8, 2 plus 0 is tw--2. 28.61."
  Output: {"id": "...", "status": "OK", "rewrite": "I lined up the decimal points (5.61 and 23.00) and added right to left: 1 + 0 = 1, 6 + 0 = 6, 5 + 3 = 8, and 2 + 0 = 2. I brought the decimal straight down, so I get 28.61."}

- Input: prob="0.41*0.31", resp="0.16", work_layout="none/mental", transcript="This?"
  Output: {"id": "...", "status": "UNRECOVERABLE", "rewrite": "UNRECOVERABLE"}

Return EVERY item in the input list (exact same `id`s, exact same count, exact same order) via the `finish` tool. Do NOT call any other tools.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "status": {"type": "string", "enum": ["OK", "UNRECOVERABLE"]},
                    "rewrite": {"type": "string"},
                },
                "required": ["id", "status", "rewrite"],
            },
        }
    },
    "required": ["items"],
}

chunk_files = sorted(CHUNKS_DIR.glob("chunk_*.json"))
log(f"Loaded {len(chunk_files)} chunks for structured step-by-step rewriting")

async def process_chunk(chunk_path):
    idx_str = chunk_path.stem.split("_")[1]
    out_path = OUT_DIR / f"out_{idx_str}.json"
    recs = json.loads(chunk_path.read_text())
    expected_ids = [r["id"] for r in recs]

    # Reuse cached valid chunk output if re-running
    if out_path.exists():
        cached = json.loads(out_path.read_text())
        if [x["id"] for x in cached] == expected_ids:
            log(f"chunk_{idx_str}: reused cached ({len(cached)} items)")
            return cached

    prompt = (
        f"Rewrite chunk_{idx_str} ({len(recs)} decimal arithmetic trials)\n\n"
        f"{INSTRUCTIONS}\n\n"
        f"INPUT TRIALS (JSON):\n{json.dumps(recs, ensure_ascii=False)}"
    )
    res = await agent(prompt, schema=SCHEMA, role=f"Rewrite chunk {idx_str}", model="inherit")
    items = res["items"]
    got_ids = [x["id"] for x in items]
    if set(got_ids) != set(expected_ids) or len(got_ids) != len(expected_ids):
        raise ValueError(f"chunk_{idx_str} ID mismatch: expected {len(expected_ids)}, got {len(got_ids)}")
    # Preserve exact input order
    by_id = {x["id"]: x for x in items}
    ordered = [by_id[i] for i in expected_ids]
    out_path.write_text(json.dumps(ordered, indent=1, ensure_ascii=False))
    n_unrec = sum(1 for x in ordered if x["status"] == "UNRECOVERABLE")
    log(f"chunk_{idx_str}: done ({len(ordered)} items, {n_unrec} UNRECOVERABLE)")
    return ordered

# Run in two clean parallel waves of 9 chunks each
phase("Wave 1 (chunks 00-08)")
res1 = await parallel(chunk_files[:9], process_chunk)

phase("Wave 2 (chunks 09-17)")
res2 = await parallel(chunk_files[9:], process_chunk)

all_items = [item for chunk in (res1 + res2) for item in chunk]
merged_path = S_DIR / "rewritten_trainval.json"
merged_path.write_text(json.dumps(all_items, indent=1, ensure_ascii=False))
n_unrec = sum(1 for x in all_items if x["status"] == "UNRECOVERABLE")
log(f"ALL DONE: {len(all_items)} items merged -> {merged_path} ({n_unrec} UNRECOVERABLE)")
print(f"MERGED {len(all_items)} items, {n_unrec} UNRECOVERABLE")
