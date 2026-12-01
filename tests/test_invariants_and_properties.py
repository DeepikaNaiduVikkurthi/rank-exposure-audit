"""Mathematical property tests for DCG, Gini invariance, ESS, and zero-bias convergence."""

from __future__ import annotations

import unittest

from rank_exposure_audit.audit import run_exposure_audit
from rank_exposure_audit.config import AuditPolicy, EvaluationConfig, SimulationConfig
from rank_exposure_audit.metrics import (
    _discount,
    _idcg,
    effective_sample_size_pct,
    exposure_gini,
)
from rank_exposure_audit.simulator import dot, generate_dataset, position_propensity


class TestMathematicalProperties(unittest.TestCase):
    def test_dcg_discount_is_one_at_rank_zero_and_strictly_decreasing(self) -> None:
        self.assertAlmostEqual(_discount(0), 1.0, places=6)
        for r in range(1, 15):
            self.assertLess(_discount(r), _discount(r - 1))

    def test_idcg_is_zero_when_all_gains_are_zero(self) -> None:
        self.assertEqual(_idcg([0.0, 0.0, 0.0], top_k=3), 0.0)

    def test_idcg_uses_only_top_k_highest_gains(self) -> None:
        self.assertAlmostEqual(_idcg([0.1, 1.0, 0.2, 0.9], top_k=2), 1.0 + 0.9 * _discount(1), 6)

    def test_gini_is_scale_invariant_for_positive_multipliers(self) -> None:
        base = [0, 1, 2, 5, 20]
        scaled = [x * 7 for x in base]
        self.assertEqual(exposure_gini(base), exposure_gini(scaled))

    def test_gini_is_permutation_invariant(self) -> None:
        a = [0, 0, 3, 12, 40]
        b = [40, 0, 12, 0, 3]
        self.assertEqual(exposure_gini(a), exposure_gini(b))

    def test_gini_of_single_item_is_zero(self) -> None:
        self.assertEqual(exposure_gini([42]), 0.0)

    def test_gini_increases_when_exposure_transfers_from_tail_to_head(self) -> None:
        balanced = [10, 10, 10, 10, 10]
        skewed = [2, 8, 10, 10, 20]
        extreme = [0, 0, 5, 5, 40]
        self.assertLess(exposure_gini(balanced), exposure_gini(skewed))
        self.assertLess(exposure_gini(skewed), exposure_gini(extreme))

    def test_kish_ess_is_invariant_to_constant_weight_scaling(self) -> None:
        w = [1.0, 2.0, 5.0, 10.0]
        scaled = [x * 3.5 for x in w]
        self.assertEqual(effective_sample_size_pct(w), effective_sample_size_pct(scaled))

    def test_kish_ess_is_bounded_between_zero_and_100(self) -> None:
        for weights in ([1.0], [1.0, 100.0], [0.5, 1.5, 3.0, 9.0]):
            ess = effective_sample_size_pct(weights)
            self.assertGreater(ess, 0.0)
            self.assertLessEqual(ess, 100.0)

    def test_zero_position_bias_eta_sets_all_propensities_to_one(self) -> None:
        for r in range(25):
            self.assertAlmostEqual(position_propensity(r, 0.0), 1.0, places=6)

    def test_zero_position_bias_makes_raw_ndcg_equal_ips_ndcg_and_ess_100(self) -> None:
        policy = AuditPolicy(
            seed=42,
            simulation=SimulationConfig(
                num_users=30,
                num_items=60,
                interactions_per_user=15,
                position_bias_eta=0.0,
                latent_dim=6,
            ),
            evaluation=EvaluationConfig(top_k=10, propensity_clip_tau=0.10),
        )
        rep = run_exposure_audit(policy)
        base = rep.results["baseline_cf"]
        self.assertAlmostEqual(base.raw_ndcg_at_k, base.ips_ndcg_at_k, places=4)
        self.assertEqual(base.ess_pct, 100.0)

    def test_higher_eta_strictly_reduces_lower_rank_propensity(self) -> None:
        self.assertLess(position_propensity(5, 1.5), position_propensity(5, 0.8))

    def test_dot_product_of_orthogonal_vectors_is_zero(self) -> None:
        self.assertEqual(dot((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), 0.0)

    def test_different_seeds_produce_distinct_catalog_embeddings(self) -> None:
        cfg = SimulationConfig(num_users=15, num_items=30, interactions_per_user=10, latent_dim=6)
        d1 = generate_dataset(cfg, seed=1)
        d2 = generate_dataset(cfg, seed=2)
        self.assertNotEqual(d1.items[0].embedding, d2.items[0].embedding)

    def test_every_logged_interaction_records_valid_propensity_and_binary_click(self) -> None:
        cfg = SimulationConfig(num_users=20, num_items=40, interactions_per_user=12, latent_dim=6)
        d = generate_dataset(cfg, seed=11)
        for rec in d.interactions:
            self.assertGreater(rec.propensity, 0.0)
            self.assertLessEqual(rec.propensity, 1.0)
            self.assertIn(rec.clicked, (0, 1))
            self.assertGreaterEqual(rec.true_relevance, 0.0)
            self.assertLessEqual(rec.true_relevance, 1.0)

    def test_total_impressions_across_catalog_equals_users_times_top_k(self) -> None:
        policy = AuditPolicy(
            seed=42,
            simulation=SimulationConfig(
                num_users=35, num_items=60, interactions_per_user=15, latent_dim=6
            ),
            evaluation=EvaluationConfig(top_k=8),
        )
        rep = run_exposure_audit(policy)
        for res in rep.results.values():
            self.assertEqual(sum(res.impressions.values()), 35 * 8)

    def test_starved_gems_never_exceed_total_hidden_gems(self) -> None:
        policy = AuditPolicy(
            seed=42,
            simulation=SimulationConfig(
                num_users=30, num_items=60, interactions_per_user=15, latent_dim=6
            ),
        )
        rep = run_exposure_audit(policy)
        for res in rep.results.values():
            self.assertGreaterEqual(res.starved_gem_count, 0)
            self.assertLessEqual(res.starved_gem_count, res.total_hidden_gems)

    def test_snips_ndcg_is_bounded_in_unit_interval(self) -> None:
        policy = AuditPolicy(
            seed=42,
            simulation=SimulationConfig(
                num_users=30, num_items=60, interactions_per_user=15, latent_dim=6
            ),
        )
        rep = run_exposure_audit(policy)
        for res in rep.results.values():
            self.assertGreaterEqual(res.snips_ndcg_at_k, 0.0)
            self.assertLessEqual(res.snips_ndcg_at_k, 1.0)

    def test_tail_coverage_is_bounded_between_zero_and_100(self) -> None:
        policy = AuditPolicy(
            seed=42,
            simulation=SimulationConfig(
                num_users=30, num_items=60, interactions_per_user=15, latent_dim=6
            ),
        )
        rep = run_exposure_audit(policy)
        for res in rep.results.values():
            self.assertGreaterEqual(res.tail_coverage_pct, 0.0)
            self.assertLessEqual(res.tail_coverage_pct, 100.0)

    def test_logged_by_user_contains_exact_interactions_per_user(self) -> None:
        cfg = SimulationConfig(num_users=15, num_items=40, interactions_per_user=14, latent_dim=6)
        d = generate_dataset(cfg, seed=5)
        self.assertEqual(len(d.logged_by_user), 15)
        for logs in d.logged_by_user.values():
            self.assertEqual(len(logs), 14)

    def test_true_relevance_table_covers_every_item_for_every_user(self) -> None:
        cfg = SimulationConfig(num_users=12, num_items=30, interactions_per_user=10, latent_dim=6)
        d = generate_dataset(cfg, seed=3)
        for u in range(12):
            self.assertEqual(len(d.true_rel_by_user[u]), 30)

    def test_multi_seed_paradox_holds_across_three_independent_seeds(self) -> None:
        for seed in (7, 19, 42):
            policy = AuditPolicy(
                seed=seed,
                simulation=SimulationConfig(
                    num_users=50, num_items=100, interactions_per_user=20, latent_dim=8
                ),
            )
            rep = run_exposure_audit(policy)
            self.assertGreater(
                rep.results["popularity_biased_candidate"].exposure_gini,
                rep.results["baseline_cf"].exposure_gini,
            )
            self.assertGreater(
                rep.results["ips_debiased_reranker"].true_ndcg_at_k,
                rep.results["popularity_biased_candidate"].true_ndcg_at_k,
            )


if __name__ == "__main__":
    unittest.main()
