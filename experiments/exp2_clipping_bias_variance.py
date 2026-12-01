"""Experiment 2: IPS propensity-clipping sweep measuring Kish ESS vs. estimator shift."""

from __future__ import annotations

import json
from pathlib import Path

from rank_exposure_audit.audit import run_exposure_audit
from rank_exposure_audit.config import load_policy
from rank_exposure_audit.simulator import generate_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp2_clipping_bias_variance.json"


def run() -> dict:
    base = load_policy(ROOT / "config" / "default_policy.json")
    dataset = generate_dataset(base.simulation, seed=base.seed)
    taus = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
    sweep: list[dict] = []

    for tau in taus:
        pol = base.with_overrides(propensity_clip_tau=tau)
        rep = run_exposure_audit(pol, dataset=dataset)
        b_res = rep.results["baseline_cf"]
        c_res = rep.results["popularity_biased_candidate"]
        i_res = rep.results["ips_debiased_reranker"]
        sweep.append(
            {
                "clip_tau": tau,
                "max_ips_weight": round(1.0 / tau, 2),
                "ess_pct": b_res.ess_pct,
                "baseline_ips_ndcg": b_res.ips_ndcg_at_k,
                "biased_ips_ndcg": c_res.ips_ndcg_at_k,
                "ips_reranker_true_ndcg": i_res.true_ndcg_at_k,
                "ips_reranker_gini": i_res.exposure_gini,
                "ips_reranker_tail_cov_pct": i_res.tail_coverage_pct,
            }
        )

    payload = {
        "experiment": "exp2_clipping_bias_variance",
        "seed": base.seed,
        "sweep": sweep,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
