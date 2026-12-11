"""Build final structured step-by-step decimal human-FT CSVs (both original 12-prob split and
2-fold held-out-problem split) from structured_rewrite/rewritten_trainval.json, and export a
50-row stratified human audit sheet for collaborators.
"""
import hashlib
import json
from pathlib import Path
import pandas as pd

S = Path(__file__).resolve().parent
E = S.parent
D = E / "data"
H_DATA = E / "heldout_problems/data"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inp = pd.read_csv(S / "inputs_trainval.csv", dtype=str)
    rew = pd.DataFrame(json.loads((S / "rewritten_trainval.json").read_text()))
    df = inp.merge(rew, left_on="global_id", right_on="id", how="left")
    df["status"] = df["status"].fillna("ORIG_NO_SPEECH")
    df["rewrite"] = df["rewrite"].fillna("")

    # Build final response_nl: OK -> "<rewrite>\n### answer: <resp>"; fallback -> "My answer is <resp>.\n### answer: <resp>"
    resp_nl = []
    has_struct = []
    for _, r in df.iterrows():
        ans = str(r["resp"]).strip()
        if r["status"] == "OK":
            resp_nl.append(f"{str(r['rewrite']).strip()}\n### answer: {ans}")
            has_struct.append("True")
        else:
            resp_nl.append(f"My answer is {ans}.\n### answer: {ans}")
            has_struct.append("False")
    df["response_nl"] = resp_nl
    df["has_reasoning"] = has_struct

    cols = ["subjid", "prob", "resp", "operation", "operands", "instruction_nl", "response_nl", "has_reasoning"]
    man = {"files": {}, "status_counts": {}}

    # 1. Original 12-problem split CSVs (verify 100% row match to answers_train/val.csv)
    for split in ["train", "val"]:
        sub = df[df["split"] == split].sort_values("row_idx_in_split", key=lambda s: s.astype(int)).reset_index(drop=True)
        ref = pd.read_csv(D / f"answers_{split}.csv", dtype=str)
        assert sub[["subjid", "prob", "resp", "instruction_nl"]].equals(ref[["subjid", "prob", "resp", "instruction_nl"]])
        out_p = D / f"reasoning_structured_{split}.csv"
        sub[cols].to_csv(out_p, index=False)
        man["files"][out_p.name] = {
            "rows": len(sub),
            "subjects": int(sub["subjid"].nunique()),
            "rows_with_structured_reasoning": int((sub["has_reasoning"] == "True").sum()),
            "fallback_rows": int((sub["has_reasoning"] != "True").sum()),
            "sha256": sha(out_p),
        }
        man["status_counts"][split] = sub["status"].value_counts().to_dict()
        print(f"Wrote {out_p.name}: rows={len(sub)}, structured={(sub['has_reasoning']=='True').sum()}, fallback={(sub['has_reasoning']!='True').sum()}")

    # 2. 2-fold held-out-problem CSVs (verify 100% row match to fold{0,1}_answers_{train,val}.csv)
    hop_man = json.loads((H_DATA / "manifest.json").read_text())
    for fold in ["fold0", "fold1"]:
        tr_probs = set(hop_man["folds"][fold]["train_probs"])
        for split in ["train", "val"]:
            src = pd.read_csv(D / f"reasoning_structured_{split}.csv", dtype=str)
            sub = src[src["prob"].isin(tr_probs)].reset_index(drop=True)
            ref = pd.read_csv(H_DATA / f"{fold}_answers_{split}.csv", dtype=str)
            assert sub[["subjid", "prob", "resp", "instruction_nl"]].equals(ref[["subjid", "prob", "resp", "instruction_nl"]])
            out_p = H_DATA / f"{fold}_reasoning_structured_{split}.csv"
            sub.to_csv(out_p, index=False)
            print(f"Wrote heldout_problems/data/{out_p.name}: rows={len(sub)}, structured={(sub['has_reasoning']=='True').sum()}")

    (D / "structured_manifest.json").write_text(json.dumps(man, indent=2) + "\n")

    # 3. Export 50-row stratified human audit sheet (train split only, balanced across 6 cells & wrong/right)
    tr = df[df["split"] == "train"].copy()
    tr["cell"] = tr["operation"] + " " + tr["operands"]
    tr["acc_num"] = tr["acc"].astype(float)
    picks = []
    # Include collaborator anchor 60011107 0.41*0.31 first
    picks.append(tr[(tr["subjid"] == "60011107") & (tr["prob"] == "0.41*0.31")].index[0])
    for cell, g in tr.groupby("cell", sort=True):
        already = [i for i in picks if tr.loc[i, "cell"] == cell]
        g_rem = g.drop(index=already)
        # ~8-9 per cell (favoring wrong trials 5:3 since error preservation is the key audit target)
        n_target = 9 if cell in ("Mul EDD", "Mul UDD") else 8
        need = n_target - len(already)
        n_w = min(5 - sum(tr.loc[i, "acc_num"] == 0.0 for i in already), (g_rem["acc_num"] == 0.0).sum(), need)
        w_idx = g_rem[g_rem["acc_num"] == 0.0].sample(n=max(0, n_w), random_state=42).index.tolist()
        picks.extend(w_idx)
        rem_need = need - len(w_idx)
        c_idx = g_rem[g_rem["acc_num"] == 1.0].sample(n=min(rem_need, (g_rem["acc_num"] == 1.0).sum()), random_state=42).index.tolist()
        picks.extend(c_idx)
    aud = tr.loc[picks].drop_duplicates(["subjid", "prob"]).sort_values(["cell", "acc_num", "subjid"]).reset_index(drop=True)

    lines = [
        "# 50-Row Stratified Human Faithfulness Audit Sheet (Structured Step-by-Step)",
        "",
        "- **Dataset:** 660 train + 215 val rows (0% test overlap); 824 structured rewrites + 39 `UNRECOVERABLE` abstains + 12 original silent rows (fall back to `My answer is X.`).",
        "- **Automated sanity checks (all 824 OK rows):** 0 answer mismatches, 0 silent math fixes, 0 banned textbook jargon hits, 94.3% / 97.3% agreement with DAX6 coded alignment, max 242 Qwen3 tokens (0 truncations).",
        "",
        "---",
        "",
    ]
    for i, r in aud.iterrows():
        tag = "CORRECT" if float(r["acc_num"]) == 1.0 else "WRONG"
        lines += [
            f"### {i+1}. `{r['prob']}` — Child `{r['subjid']}` ({r['cell']}, **{tag}**, written: `{r['resp']}`, true: `{r['key']}`, status: `{r['status']}`)",
            f"- **DAX6 written work:** layout=`{r['work_layout']}`, align=`{r['work_alignment']}`, ops=`{r['work_operand_1']}` / `{r['work_operand_2']}`, dplace=`{r['dplace']}`",
            f"- **Raw transcript:** {r['reasoning_digits']}",
            f"- **Structured rewrite:** {r['rewrite'] if r['status'] == 'OK' else '[FALLBACK: My answer is ' + str(r['resp']) + '.]'}",
            "",
        ]
    out_md = S / "structured_audit_sample_50.md"
    out_md.write_text("\n".join(lines))
    print(f"Wrote 50-row human audit sheet ({len(aud)} rows) -> {out_md}")


if __name__ == "__main__":
    main()
