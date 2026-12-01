"""Property tests for policy validation, overrides, and SQLite exposure views."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from rank_exposure_audit.audit import run_exposure_audit
from rank_exposure_audit.config import (
    AuditPolicy,
    EvaluationConfig,
    PolicyError,
    SimulationConfig,
    load_policy,
)
from rank_exposure_audit.storage import persist_exposure_report, query_starved_gems

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPolicyValidation(unittest.TestCase):
    def test_default_policy_loads_and_validates(self) -> None:
        p = load_policy(REPO_ROOT / "config" / "default_policy.json")
        self.assertEqual(p.seed, 42)
        self.assertEqual(p.simulation.num_users, 300)
        self.assertEqual(p.simulation.num_items, 400)

    def test_missing_policy_raises_policy_error(self) -> None:
        with self.assertRaises(PolicyError):
            load_policy(REPO_ROOT / "config" / "missing.json")

    def test_malformed_json_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text("{bad", encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(p)

    def test_non_object_root_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "list.json"
            p.write_text("[1, 2]", encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(p)

    def test_non_object_section_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sec.json"
            p.write_text(json.dumps({"simulation": "bad"}), encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(p)

    def test_unknown_field_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "extra.json"
            p.write_text(json.dumps({"simulation": {"nope": 1}}), encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(p)

    def test_negative_seed_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(seed=-1).validate()

    def test_small_user_count_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(simulation=SimulationConfig(num_users=5)).validate()

    def test_small_item_count_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(simulation=SimulationConfig(num_items=10)).validate()

    def test_interactions_exceeding_items_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(
                simulation=SimulationConfig(num_items=30, interactions_per_user=40)
            ).validate()

    def test_invalid_head_share_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(simulation=SimulationConfig(head_item_share=0.01)).validate()

    def test_invalid_mid_share_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(simulation=SimulationConfig(mid_item_share=0.60)).validate()

    def test_head_plus_mid_leaving_no_tail_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(
                simulation=SimulationConfig(head_item_share=0.45, mid_item_share=0.48)
            ).validate()

    def test_invalid_position_bias_eta_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(simulation=SimulationConfig(position_bias_eta=-0.5)).validate()

    def test_invalid_latent_dim_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(simulation=SimulationConfig(latent_dim=2)).validate()

    def test_invalid_top_k_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(top_k=0)).validate()

    def test_invalid_clip_tau_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(propensity_clip_tau=0.0)).validate()

    def test_invalid_max_gini_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(max_allowed_gini=1.5)).validate()

    def test_invalid_min_tail_coverage_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(min_tail_coverage_pct=-1.0)).validate()

    def test_invalid_retraining_rounds_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(retraining_rounds=0)).validate()

    def test_with_overrides_preserves_original_policy(self) -> None:
        base = AuditPolicy()
        mod = base.with_overrides(seed=99, top_k=5, propensity_clip_tau=0.25, position_bias_eta=1.5)
        self.assertEqual(mod.seed, 99)
        self.assertEqual(mod.evaluation.top_k, 5)
        self.assertEqual(mod.evaluation.propensity_clip_tau, 0.25)
        self.assertEqual(mod.simulation.position_bias_eta, 1.5)
        self.assertEqual(base.seed, 42)


class TestSQLiteStorage(unittest.TestCase):
    def test_persist_and_query_views_match_report_starvation_counts(self) -> None:
        policy = AuditPolicy(
            simulation=SimulationConfig(
                num_users=40,
                num_items=60,
                interactions_per_user=15,
                latent_dim=6,
            ),
            evaluation=EvaluationConfig(top_k=5),
        )
        report = run_exposure_audit(policy)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "exp.sqlite"
            persist_exposure_report(report, db, run_id="r1")
            persist_exposure_report(report, db, run_id="r1")
            rows = query_starved_gems(db, "r1")
            self.assertEqual(len(rows), 3)
            for row in rows:
                expected = report.results[row["ranker_name"]].starved_gem_count
                self.assertEqual(row["starved_gems"], expected)

            conn = sqlite3.connect(str(db))
            try:
                tiers = conn.execute(
                    "SELECT COUNT(*) FROM v_tier_exposure_share WHERE run_id = ?",
                    ("r1",),
                ).fetchone()
                self.assertEqual(tiers[0], 9)
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
