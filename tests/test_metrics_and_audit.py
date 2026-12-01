"""Property tests for Exposure Gini, Kish ESS, IPS-NDCG, paired audit, and feedback loop."""

from __future__ import annotations

import unittest

from rank_exposure_audit.audit import run_exposure_audit, simulate_feedback_loop
from rank_exposure_audit.config import AuditPolicy, EvaluationConfig, SimulationConfig
from rank_exposure_audit.metrics import effective_sample_size_pct, exposure_gini


class TestMetrics(unittest.TestCase):
    def test_exposure_gini_is_zero_for_uniform_distribution(self) -> None:
        self.assertEqual(exposure_gini([10, 10, 10, 10, 10]), 0.0)

    def test_exposure_gini_is_zero_for_all_zero_counts(self) -> None:
        self.assertEqual(exposure_gini([0, 0, 0]), 0.0)

    def test_exposure_gini_approaches_one_for_monopoly_distribution(self) -> None:
        counts = [0] * 99 + [1000]
        self.assertGreater(exposure_gini(counts), 0.98)

    def test_exposure_gini_rejects_empty_list(self) -> None:
        with self.assertRaises(ValueError):
            exposure_gini([])

    def test_kish_ess_is_100_pct_for_uniform_weights(self) -> None:
        self.assertEqual(effective_sample_size_pct([2.0, 2.0, 2.0, 2.0]), 100.0)

    def test_kish_ess_drops_sharply_under_heavy_tailed_weights(self) -> None:
        ess = effective_sample_size_pct([1.0, 1.0, 1.0, 1.0, 50.0])
        self.assertLess(ess, 30.0)

    def test_kish_ess_handles_empty_and_zero_weights(self) -> None:
        self.assertEqual(effective_sample_size_pct([]), 0.0)
        self.assertEqual(effective_sample_size_pct([0.0, 0.0]), 0.0)


class TestExposureAuditAndFeedbackLoop(unittest.TestCase):
    def _policy(self) -> AuditPolicy:
        return AuditPolicy(
            seed=42,
            simulation=SimulationConfig(
                num_users=60,
                num_items=100,
                interactions_per_user=20,
                latent_dim=8,
            ),
            evaluation=EvaluationConfig(top_k=10, propensity_clip_tau=0.10, retraining_rounds=4),
        )

    def test_popularity_biased_candidate_inflates_gini_and_loses_true_ndcg(self) -> None:
        report = run_exposure_audit(self._policy())
        base = report.results["baseline_cf"]
        biased = report.results["popularity_biased_candidate"]
        ips = report.results["ips_debiased_reranker"]

        self.assertGreater(biased.raw_ndcg_at_k, base.raw_ndcg_at_k)
        self.assertLess(biased.true_ndcg_at_k, base.true_ndcg_at_k)
        self.assertGreater(biased.exposure_gini, base.exposure_gini)
        self.assertGreater(ips.true_ndcg_at_k, biased.true_ndcg_at_k)
        self.assertGreater(ips.tail_coverage_pct, biased.tail_coverage_pct)
        self.assertLess(ips.starved_gem_count, biased.starved_gem_count)

    def test_audit_is_strictly_deterministic(self) -> None:
        p = self._policy()
        r1 = run_exposure_audit(p)
        r2 = run_exposure_audit(p)
        self.assertEqual(
            r1.results["baseline_cf"].exposure_gini,
            r2.results["baseline_cf"].exposure_gini,
        )
        self.assertEqual(
            r1.results["ips_debiased_reranker"].true_ndcg_at_k,
            r2.results["ips_debiased_reranker"].true_ndcg_at_k,
        )

    def test_higher_clip_tau_increases_kish_ess(self) -> None:
        p_low = self._policy().with_overrides(propensity_clip_tau=0.02)
        p_high = self._policy().with_overrides(propensity_clip_tau=0.35)
        r_low = run_exposure_audit(p_low)
        r_high = run_exposure_audit(p_high)
        self.assertGreater(
            r_high.results["baseline_cf"].ess_pct,
            r_low.results["baseline_cf"].ess_pct,
        )

    def test_feedback_loop_returns_all_rounds_with_lower_ips_gini(self) -> None:
        rounds = simulate_feedback_loop(self._policy())
        self.assertEqual(len(rounds), 4)
        self.assertLess(rounds[-1].ips_gini, rounds[-1].naive_gini)
        self.assertGreater(
            rounds[-1].ips_tail_coverage_pct,
            rounds[-1].naive_tail_coverage_pct,
        )


if __name__ == "__main__":
    unittest.main()
