"""Collect machine-verified test, coverage, and experiment metrics into docs/metrics.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "docs" / "experiments"
OUT_PATH = ROOT / "docs" / "metrics.json"


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required report missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect verified exposure audit metrics.")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-experiments", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_tests:
        _run_cmd(
            [
                sys.executable,
                "tools/run_tests.py",
                "--junit",
                "reports/junit.xml",
                "--coverage-json",
                "reports/coverage.json",
            ]
        )

    if not args.skip_experiments:
        _run_cmd([sys.executable, "experiments/run_all.py"])

    cov = _load_json(ROOT / "reports" / "coverage.json")
    exp1 = _load_json(EXP_DIR / "exp1_ranker_paradox.json")
    exp2 = _load_json(EXP_DIR / "exp2_clipping_bias_variance.json")
    exp3 = _load_json(EXP_DIR / "exp3_feedback_loop_drift.json")

    base = exp1["rankers"]["baseline_cf"]
    biased = exp1["rankers"]["popularity_biased_candidate"]
    ips = exp1["rankers"]["ips_debiased_reranker"]
    sweep = {row["clip_tau"]: row for row in exp2["sweep"]}

    metrics = {
        "tests_total": cov["tests_total"],
        "coverage_line_pct": cov["coverage_line_pct"],
        "num_users": exp1["num_users"],
        "num_items": exp1["num_items"],
        "total_interactions": exp1["total_interactions"],
        "biased_raw_lift_pct": exp1["biased_vs_baseline_raw_ndcg_lift_pct"],
        "biased_true_delta_pct": exp1["biased_vs_baseline_true_ndcg_delta_pct"],
        "baseline_raw_ndcg": base["raw_ndcg_at_k"],
        "biased_raw_ndcg": biased["raw_ndcg_at_k"],
        "baseline_true_ndcg": base["true_ndcg_at_k"],
        "biased_true_ndcg": biased["true_ndcg_at_k"],
        "ips_true_ndcg": ips["true_ndcg_at_k"],
        "ips_offline_ips_ndcg": ips["ips_ndcg_at_k"],
        "ips_support_gap": exp1["ips_support_paradox_gap"],
        "baseline_gini": base["exposure_gini"],
        "biased_gini": biased["exposure_gini"],
        "ips_gini": ips["exposure_gini"],
        "baseline_tail_cov_pct": base["tail_coverage_pct"],
        "ips_tail_cov_pct": ips["tail_coverage_pct"],
        "biased_starved_gems": biased["starved_gem_count"],
        "total_hidden_gems": biased["total_hidden_gems"],
        "ess_tau_002_pct": sweep[0.02]["ess_pct"],
        "ess_tau_010_pct": sweep[0.1]["ess_pct"],
        "ess_tau_050_pct": sweep[0.5]["ess_pct"],
        "round4_naive_gini": exp3["rounds"][-1]["naive_gini"],
        "round4_ips_gini": exp3["rounds"][-1]["ips_gini"],
        "round4_tail_cov_gap_pp": exp3["final_tail_coverage_gap_pp"],
    }

    anchors = {
        "tests_total": ["{} tests"],
        "coverage_line_pct": ["{}% line coverage"],
        "num_users": ["{} users"],
        "num_items": ["{} catalog items", "{} items"],
        "total_interactions": ["{} logged interactions"],
        "biased_raw_lift_pct": ["+{}% raw NDCG@10"],
        "biased_true_delta_pct": ["{}% true NDCG@10"],
        "baseline_raw_ndcg": ["baseline raw NDCG@10 of {}"],
        "biased_raw_ndcg": ["biased raw NDCG@10 of {}"],
        "baseline_true_ndcg": ["baseline True-NDCG@10 of {}"],
        "biased_true_ndcg": ["biased True-NDCG@10 of {}"],
        "ips_true_ndcg": ["{} True-NDCG@10"],
        "ips_offline_ips_ndcg": ["offline IPS-NDCG@10 of {}"],
        "ips_support_gap": ["support gap of {}"],
        "baseline_gini": ["baseline Gini of {}"],
        "biased_gini": ["Gini of {}"],
        "ips_gini": ["IPS Gini of {}"],
        "baseline_tail_cov_pct": ["{}% baseline tail coverage"],
        "ips_tail_cov_pct": ["{}% tail coverage"],
        "biased_starved_gems": ["starves all {}/80 hidden gems"],
        "total_hidden_gems": ["{} hidden gems"],
        "ess_tau_002_pct": ["{}% ESS at tau=0.02"],
        "ess_tau_010_pct": ["{}% ESS at tau=0.10"],
        "ess_tau_050_pct": ["{}% ESS at tau=0.50"],
        "round4_naive_gini": ["naive Gini reaches {}"],
        "round4_ips_gini": ["IPS Gini stays at {}"],
        "round4_tail_cov_gap_pp": ["{} pp tail-coverage advantage"],
    }

    payload = {
        "metrics": metrics,
        "anchors": anchors,
        "checked_documents": [
            "README.md",
            "CHANGELOG.md",
            "docs/adr/ADR-001-ips-and-exposure-gini-over-raw-ndcg.md",
            "docs/adr/ADR-002-propensity-clipping-and-ess-tradeoff.md",
            "docs/adr/ADR-003-offline-examination-model-boundary.md",
        ],
        "note": "Every value is produced by running the test suite and deterministic experiments.",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(metrics)} verified metrics to {OUT_PATH.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
