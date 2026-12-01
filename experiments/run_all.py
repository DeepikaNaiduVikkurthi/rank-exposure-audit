"""Run all three deterministic exposure experiments and print a compact summary."""

from __future__ import annotations

from experiments import (
    exp1_ranker_paradox,
    exp2_clipping_bias_variance,
    exp3_feedback_loop_drift,
)


def main() -> int:
    e1 = exp1_ranker_paradox.run()
    e2 = exp2_clipping_bias_variance.run()
    e3 = exp3_feedback_loop_drift.run()

    print("Completed 3 deterministic experiments:")
    print(
        f"  Exp 1 (Paradox):    Biased Raw NDCG {e1['biased_vs_baseline_raw_ndcg_lift_pct']:+.2f}% "
        f"| True NDCG {e1['biased_vs_baseline_true_ndcg_delta_pct']:+.2f}% "
        f"| Starved Gems {e1['rankers']['popularity_biased_candidate']['starved_gem_count']}/80"
    )
    print(
        f"  Exp 2 (Clipping):   tau=0.02 ESS={e2['sweep'][0]['ess_pct']}% -> "
        f"tau=0.50 ESS={e2['sweep'][-1]['ess_pct']}%"
    )
    print(
        f"  Exp 3 (Feedback):   Round 4 Naive Gini={e3['rounds'][-1]['naive_gini']} "
        f"vs IPS Gini={e3['rounds'][-1]['ips_gini']} "
        f"(Tail Cov Gap={e3['final_tail_coverage_gap_pp']} pp)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
