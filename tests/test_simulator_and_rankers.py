"""Property tests for examination-bias simulator, propensities, and rankers."""

from __future__ import annotations

import math
import unittest

from rank_exposure_audit.config import SimulationConfig
from rank_exposure_audit.rankers import rank_all_users
from rank_exposure_audit.simulator import (
    _sigmoid,
    dot,
    generate_dataset,
    position_propensity,
)


class TestSimulator(unittest.TestCase):
    def _small_cfg(self) -> SimulationConfig:
        return SimulationConfig(
            num_users=30,
            num_items=60,
            interactions_per_user=15,
            latent_dim=6,
        )

    def test_dataset_generation_is_deterministic_for_identical_seed(self) -> None:
        cfg = self._small_cfg()
        d1 = generate_dataset(cfg, seed=42)
        d2 = generate_dataset(cfg, seed=42)
        self.assertEqual(d1.items, d2.items)
        self.assertEqual(d1.interactions, d2.interactions)
        self.assertEqual(len(d1.interactions), 30 * 15)

    def test_catalog_contains_head_mid_tail_and_hidden_gems(self) -> None:
        d = generate_dataset(self._small_cfg(), seed=42)
        tiers = {it.tier for it in d.items}
        self.assertEqual(tiers, {"head", "mid", "tail"})
        gems = [it for it in d.items if it.is_hidden_gem]
        self.assertGreater(len(gems), 0)
        for gem in gems:
            self.assertEqual(gem.tier, "tail")
            self.assertGreaterEqual(gem.true_quality, 0.78)

    def test_item_and_user_embeddings_are_unit_normalized(self) -> None:
        d = generate_dataset(self._small_cfg(), seed=7)
        for vec in (d.items[0].embedding, d.users[0].embedding):
            norm = math.sqrt(dot(vec, vec))
            self.assertAlmostEqual(norm, 1.0, places=6)

    def test_position_propensity_decays_monotonically_with_rank(self) -> None:
        p0 = position_propensity(0, 1.15)
        p1 = position_propensity(1, 1.15)
        p9 = position_propensity(9, 1.15)
        self.assertAlmostEqual(p0, 1.0, places=6)
        self.assertGreater(p0, p1)
        self.assertGreater(p1, p9)

    def test_negative_rank_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            position_propensity(-1, 1.0)

    def test_sigmoid_handles_positive_and_negative_extremes(self) -> None:
        self.assertGreater(_sigmoid(10.0), 0.99)
        self.assertLess(_sigmoid(-10.0), 0.01)
        self.assertAlmostEqual(_sigmoid(0.0), 0.5, places=6)


class TestRankers(unittest.TestCase):
    def setUp(self) -> None:
        self.data = generate_dataset(
            SimulationConfig(num_users=30, num_items=60, interactions_per_user=15, latent_dim=6),
            seed=42,
        )

    def test_all_three_rankers_return_unique_top_k_items_per_user(self) -> None:
        for name in ("baseline_cf", "popularity_biased_candidate", "ips_debiased_reranker"):
            ranked = rank_all_users(self.data, name, top_k=10, clip_tau=0.10)
            self.assertEqual(len(ranked), 30)
            for items in ranked.values():
                self.assertEqual(len(items), 10)
                self.assertEqual(len(set(items)), 10)

    def test_unknown_ranker_name_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            rank_all_users(self.data, "nonexistent", top_k=5)


if __name__ == "__main__":
    unittest.main()
