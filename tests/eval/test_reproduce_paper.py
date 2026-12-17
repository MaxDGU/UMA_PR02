"""End-to-end verification test that local repo artifacts reproduce all published paper numbers."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.reproduce_paper import EXPECTED_PAPER_CHECKS, compute_all, verify


def test_reproduce_all_published_paper_metrics() -> None:
    res = compute_all()
    mismatches = verify(res)
    assert not mismatches, f"Paper metric mismatches ({len(mismatches)}/{len(EXPECTED_PAPER_CHECKS)}):\n" + "\n".join(mismatches)
