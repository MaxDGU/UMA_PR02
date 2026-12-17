"""Build decimal human-FT data: answers-only vs. child think-aloud reasoning, on the 2026-07-28 rerun split.

Split (plan_and_logs/rerun_decimals.md): sorted participant IDs, stratified by (grade, school), seed 42;
19 test, then 18 val from the remainder, 55 train. Missing responses are dropped after assignment.

Targets (identical rows in both arms; only response_nl differs):
  answers   : "My answer is {resp}.\n### answer: {resp}"
  reasoning : "{child's think-aloud speech}\n### answer: {resp}"
Think-aloud text comes from DAX6 Section A transcripts, joined on (subjid, prob). Kept verbatim (numbers stay
as spoken words). Removed: interviewer turns, bracketed annotations ([pause], [inaudible], ...), filler-only
turns at the start/end, and the trailing 1-5 confidence rating. Trials with no child speech fall back to the
answers-only target.
"""
import argparse, json, os, re, hashlib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

E = Path(__file__).resolve().parent
D = E / "data"
DEFAULT_XLSX = Path(os.environ.get("DAX6_XLSX", "DAX6_data.xlsx"))
SRC = D / "decimal_human_responses.csv"

FILLER = {"okay", "ok", "um", "uh", "umm", "uhh", "mhm", "mm", "hmm", "yes", "yeah", "yep", "no", "alright",
          "all", "right", "so", "and", "oh", "sure", "done", "i", "think", "um-hm", "uh-huh", "mmhm"}
CONF = {"one", "two", "three", "four", "five", "1", "2", "3", "4", "5"}
TRAIL_CONF = re.compile(
    r"(?:(?<=[.!?])|\band\b|^)\s*(?:and\s+)?(?:(?:um+|uh+|okay|so|yeah)[,.]?\s+)*"
    r"(?:(?:i\s+)?(?:think|guess)\s+)?"
    r"(?:i(?:'ll| will| would|'d|'m gonna|'m going to)?\s+)?(?:just\s+)?"
    r"(?:(?:give|gave|say|circle|circled|put)\s+(?:(?:it|this|that|myself)\s+)?(?:a\s+)?|(?:number|maybe|probably|like|about)\s+)?"
    r"(?:a\s+)?(?:one|two|three|four|five|[1-5])(?:\s+(?:confident|out of five))?\s*[.!?]*\s*$", re.I)
SPEAKER = re.compile(r"(?im)^\s*([IP])\s*:\s*")


def words(s):
    return re.findall(r"[a-z0-9'-]+", s.lower())


def child_text(transcript):
    if not isinstance(transcript, str) or not transcript.strip():
        return "", False
    parts = SPEAKER.split(transcript)
    turns = [(parts[i].upper(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    p = []
    for sp, t in turns:
        if sp != "P":
            continue
        t = re.sub(r"\[[^\]]*\]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            p.append(t)
    while p and set(words(p[0])) <= FILLER:
        p.pop(0)
    text = " ".join(p).strip()
    dropped_conf = False
    t2 = TRAIL_CONF.sub("", text, count=1).rstrip(" ,;")  # one trailing 1-5 confidence rating
    if t2 and t2 != text:
        text, dropped_conf = t2, True
    while True:  # trailing remarks about confidence, or filler-only sentences
        sents = re.split(r"(?<=[.!?])\s+", text)
        if len(sents) > 1 and ("confiden" in sents[-1].lower() or set(words(sents[-1])) <= FILLER):
            text, dropped_conf = " ".join(sents[:-1]).strip(), True
        else:
            break
    return text, dropped_conf


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Build decimal human-FT train/val/test CSVs from DAX6 transcripts.")
    ap.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX, help="Path to Braithwaite et al. (2022) DAX6 Excel workbook.")
    args = ap.parse_args()
    XLSX = args.xlsx
    h = pd.read_csv(SRC, dtype={"subjid": str, "resp": str, "prob": str})
    P = h.drop_duplicates("subjid")[["subjid", "grade", "school"]].sort_values("subjid").reset_index(drop=True)
    P["stratum"] = P.grade.astype(str) + "_" + P.school.astype(str)
    rest, test = train_test_split(P, test_size=19, stratify=P.stratum, random_state=42)
    train, val = train_test_split(rest, test_size=18, stratify=rest.stratum, random_state=42)
    ids = {"train": sorted(train.subjid), "val": sorted(val.subjid), "test": sorted(test.subjid)}
    assert not (set(ids["train"]) & set(ids["val"]) | set(ids["train"]) & set(ids["test"]) | set(ids["val"]) & set(ids["test"]))

    x = pd.read_excel(XLSX, "trials", dtype={"subjid": str, "resp": str, "prob": str})
    a = x[x.section == "A"][["subjid", "prob", "resp", "transcript"]].rename(columns={"resp": "resp_xlsx"})
    m = h.merge(a, on=["subjid", "prob"], how="left", validate="one_to_one")
    assert m.transcript.notna().sum() >= 1100
    ok = m.resp.isna() | (m.resp.str.strip() == m.resp_xlsx.astype(str).str.strip())
    assert ok.all(), m[~ok][["subjid", "prob", "resp", "resp_xlsx"]]
    ct = m.transcript.map(child_text)
    m["reasoning"] = ct.map(lambda t: t[0]); m["conf_dropped"] = ct.map(lambda t: t[1])

    m = m[m.resp.notna()].copy()
    m["resp"] = m.resp.str.strip()
    m["instruction_nl"] = "Solve this decimal problem: " + m.prob + "=?"
    ans = "My answer is " + m.resp + ".\n### answer: " + m.resp
    m["has_reasoning"] = m.reasoning.str.len() > 0
    reas = m.reasoning + "\n### answer: " + m.resp
    m["resp_answers"] = ans
    m["resp_reasoning"] = reas.where(m.has_reasoning, ans)

    cols = ["subjid", "prob", "resp", "operation", "operands", "instruction_nl", "response_nl", "has_reasoning"]
    man = {"source_csv": str(SRC), "source_sha256": sha(SRC), "xlsx": str(XLSX), "xlsx_sha256": sha(XLSX),
           "split_ids": ids, "files": {}}
    for split in ["train", "val"]:
        s = m[m.subjid.isin(ids[split])]
        assert s.prob.nunique() == 12
        for arm, col in [("answers", "resp_answers"), ("reasoning", "resp_reasoning")]:
            out = s.assign(response_nl=s[col])[cols]
            f = D / f"{arm}_{split}.csv"
            out.to_csv(f, index=False)
            man["files"][f.name] = {"rows": len(out), "subjects": out.subjid.nunique(), "sha256": sha(f),
                                    "rows_with_reasoning": int(out.has_reasoning.sum()) if arm == "reasoning" else 0}
    t = m[m.subjid.isin(ids["test"])][["subjid", "prob", "resp", "operation", "operands", "acc"]]
    t.to_csv(D / "test_humans.csv", index=False)
    man["files"]["test_humans.csv"] = {"rows": len(t), "subjects": t.subjid.nunique(), "sha256": sha(D / "test_humans.csv")}
    man["conf_rating_dropped_rows"] = int(m.conf_dropped.sum())
    (D / "manifest.json").write_text(json.dumps(man, indent=1))
    for k, v in man["files"].items():
        print(k, v["rows"], v["subjects"], v.get("rows_with_reasoning", ""))
    assert man["files"]["answers_train.csv"]["rows"] == 660 and man["files"]["answers_val.csv"]["rows"] == 215 and len(t) == 228
    print("confidence ratings stripped:", man["conf_rating_dropped_rows"])


if __name__ == "__main__":
    main()
