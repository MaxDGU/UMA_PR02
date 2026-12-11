"""Build 2-fold held-out-problem x held-out-participant decimal human-FT datasets.

Matches the fraction evaluation protocol (0% participant overlap AND 0% problem overlap):
- Participant split is identical to ../data/manifest.json: 55 train / 18 val / 19 test children.
- The 12 DAX6 Section A problems (6 operation x operand cells x 2 problems each) are split into
  two balanced 6-problem sets (1 problem per cell in each set, matched all-92 difficulty ~64%):
    Set A: 0.415+52, 12.3+5.6, 2.46+4.1, 31*3.2, 0.41*0.31, 0.32*2.1  (all-92 mean acc 63.7%)
    Set B: 5.61+23, 24.45+0.34, 0.826+0.12, 14*0.21, 2.4*1.2, 2.3*0.13 (all-92 mean acc 64.9%)
- Fold 0: train & val strictly on Set A (6 probs); evaluate strictly on unseen Set B (6 probs).
- Fold 1: train & val strictly on Set B (6 probs); evaluate strictly on unseen Set A (6 probs).
- Pooling Fold 0 + Fold 1 test rollouts evaluates all 228 responses in test_humans.csv across all
  12 problems with 0% problem overlap and 0% participant overlap.
"""
import hashlib
import json
from pathlib import Path
import pandas as pd

H = Path(__file__).resolve().parent
D_OUT = H / "data"
D_SRC = H.parent / "data"
D_OUT.mkdir(parents=True, exist_ok=True)

SET_A = ["0.415+52", "12.3+5.6", "2.46+4.1", "31*3.2", "0.41*0.31", "0.32*2.1"]
SET_B = ["5.61+23", "24.45+0.34", "0.826+0.12", "14*0.21", "2.4*1.2", "2.3*0.13"]

FOLDS = {
    "fold0": {"train_probs": sorted(SET_A), "test_probs": sorted(SET_B)},
    "fold1": {"train_probs": sorted(SET_B), "test_probs": sorted(SET_A)},
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert set(SET_A).isdisjoint(set(SET_B))
    assert len(SET_A) == 6 and len(SET_B) == 6

    test_all = pd.read_csv(D_SRC / "test_humans.csv", dtype={"subjid": str, "prob": str, "resp": str})
    assert set(test_all.prob.unique()) == set(SET_A) | set(SET_B)

    # Verify 1 problem per cell in each set
    cells_a = set(test_all[test_all.prob.isin(SET_A)].apply(lambda r: (r.operation, r.operands), axis=1))
    cells_b = set(test_all[test_all.prob.isin(SET_B)].apply(lambda r: (r.operation, r.operands), axis=1))
    assert len(cells_a) == 6 and len(cells_b) == 6 and cells_a == cells_b

    manifest = {"folds": FOLDS, "files": {}}

    for fold_name, spec in FOLDS.items():
        tr_probs = set(spec["train_probs"])
        te_probs = set(spec["test_probs"])

        for data_kind in ["answers", "reasoning_digits"]:
            for split in ["train", "val"]:
                src = pd.read_csv(D_SRC / f"{data_kind}_{split}.csv", dtype=str)
                sub = src[src.prob.isin(tr_probs)].reset_index(drop=True)
                assert set(sub.prob.unique()) == tr_probs
                assert set(sub.prob.unique()).isdisjoint(te_probs)
                assert set(sub.subjid.unique()).isdisjoint(set(test_all.subjid.unique()))
                out_path = D_OUT / f"{fold_name}_{data_kind}_{split}.csv"
                sub.to_csv(out_path, index=False)
                manifest["files"][out_path.name] = {
                    "rows": len(sub),
                    "subjects": int(sub.subjid.nunique()),
                    "probs": sorted(sub.prob.unique()),
                    "sha256": sha(out_path),
                }

        te_sub = test_all[test_all.prob.isin(te_probs)].reset_index(drop=True)
        assert len(te_sub) == 114 and set(te_sub.prob.unique()) == te_probs
        te_path = D_OUT / f"{fold_name}_test_humans.csv"
        te_sub.to_csv(te_path, index=False)
        manifest["files"][te_path.name] = {
            "rows": len(te_sub),
            "subjects": int(te_sub.subjid.nunique()),
            "probs": sorted(te_sub.prob.unique()),
            "sha256": sha(te_path),
        }

    (D_OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for k, v in manifest["files"].items():
        print(f"{k:40s} rows={v['rows']:3d} subj={v['subjects']:2d} probs={len(v['probs'])}")


if __name__ == "__main__":
    main()
