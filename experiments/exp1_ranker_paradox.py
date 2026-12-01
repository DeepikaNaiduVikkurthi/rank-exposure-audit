"""Experiment 1: Paired ranker paradox over 15,000 position-biased interactions."""

from __future__ import annotations

import json
from pathlib import Path

from rank_exposure_audit.audit import RANKER_NAMES, run_exposure_audit
from rank_exposure_audit.config import load_policy

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp1_ranker_paradox.json"


def run() -> dict:
    policy = load_policy(ROOT / "config" / "default_policy.json")
    report = run_exposure_audit(policy)

    base = report.results["baseline_cf"]
    biased = report.results["popularity_biased_candidate"]
    ips = report.results["ips_debiased_reranker"]

    raw_lift_pct = round(
        100.0 * (biased.raw_ndcg_at_k - base.raw_ndcg_at_k) / base.raw_ndcg_at_k, 2
    )
    true_drop_pct = round(
        100.0 * (biased.true_ndcg_at_k - base.true_ndcg_at_k) / base.true_ndcg_at_k, 2
    )

    payload = {
        "experiment": "exp1_ranker_paradox",
        "seed": policy.seed,
        "num_users": report.num_users,
        "num_items": report.num_items,
        "total_interactions": report.total_interactions,
        "top_k": policy.evaluation.top_k,
        "propensity_clip_tau": policy.evaluation.propensity_clip_tau,
        "biased_vs_baseline_raw_ndcg_lift_pct": raw_lift_pct,
        "biased_vs_baseline_true_ndcg_delta_pct": true_drop_pct,
        "rankers": {
            name: {
                "raw_ndcg_at_k": report.results[name].raw_ndcg_at_k,
                "ips_ndcg_at_k": report.results[name].ips_ndcg_at_k,
                "snips_ndcg_at_k": report.results[name].snips_ndcg_at_k,
                "true_ndcg_at_k": report.results[name].true_ndcg_at_k,
                "exposure_gini": report.results[name].exposure_gini,
                "tail_coverage_pct": report.results[name].tail_coverage_pct,
                "starved_gem_count": report.results[name].starved_gem_count,
                "total_hidden_gems": report.results[name].total_hidden_gems,
                "ess_pct": report.results[name].ess_pct,
            }
            for name in RANKER_NAMES
        },
        "ips_support_paradox_gap": round(ips.true_ndcg_at_k - ips.ips_ndcg_at_k, 4),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
