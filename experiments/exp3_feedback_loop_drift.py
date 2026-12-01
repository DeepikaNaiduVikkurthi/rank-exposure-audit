"""Experiment 3: Multi-round retraining feedback loop (naive clicks vs. IPS debiasing)."""

from __future__ import annotations

import json
from pathlib import Path

from rank_exposure_audit.audit import simulate_feedback_loop
from rank_exposure_audit.config import load_policy

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp3_feedback_loop_drift.json"


def run() -> dict:
    policy = load_policy(ROOT / "config" / "default_policy.json")
    rounds = simulate_feedback_loop(policy)

    rows = [
        {
            "round": r.round_index,
            "naive_gini": r.naive_gini,
            "naive_tail_coverage_pct": r.naive_tail_coverage_pct,
            "ips_gini": r.ips_gini,
            "ips_tail_coverage_pct": r.ips_tail_coverage_pct,
        }
        for r in rounds
    ]
    payload = {
        "experiment": "exp3_feedback_loop_drift",
        "seed": policy.seed,
        "retraining_rounds": len(rows),
        "rounds": rows,
        "naive_gini_delta": round(rows[-1]["naive_gini"] - rows[0]["naive_gini"], 4),
        "final_tail_coverage_gap_pp": round(
            rows[-1]["ips_tail_coverage_pct"] - rows[-1]["naive_tail_coverage_pct"], 2
        ),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
