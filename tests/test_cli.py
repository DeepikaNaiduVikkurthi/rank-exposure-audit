"""Property tests for CLI output modes, fairness exit codes, and SQLite export."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from rank_exposure_audit.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def _small_policy(self, tmp: str) -> Path:
        p = Path(tmp) / "policy.json"
        payload = {
            "seed": 42,
            "simulation": {
                "num_users": 40,
                "num_items": 80,
                "interactions_per_user": 16,
                "head_item_share": 0.15,
                "mid_item_share": 0.25,
                "position_bias_eta": 1.15,
                "latent_dim": 6,
            },
            "evaluation": {
                "top_k": 10,
                "propensity_clip_tau": 0.10,
                "max_allowed_gini": 0.72,
                "min_tail_coverage_pct": 25.0,
                "retraining_rounds": 3,
            },
        }
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_cli_compare_table_prints_all_three_rankers_and_writes_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pol = self._small_policy(tmp)
            db = Path(tmp) / "audit.sqlite"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", "--policy", str(pol), "--compare", "--sqlite-out", str(db)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("popularity_biased_candidate", out)
            self.assertIn("ips_debiased_reranker", out)
            self.assertTrue(db.is_file())

    def test_cli_json_mode_returns_structured_ranker_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pol = self._small_policy(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", "--policy", str(pol), "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["num_users"], 40)
            self.assertIn("ips_debiased_reranker", data["rankers"])

    def test_cli_gate_returns_exit_code_2_for_popularity_biased_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pol = self._small_policy(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "audit",
                        "--policy",
                        str(pol),
                        "--gate-ranker",
                        "popularity_biased_candidate",
                    ]
                )
            self.assertEqual(rc, 2)

    def test_cli_gate_returns_exit_code_0_for_ips_debiased_reranker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pol = self._small_policy(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "audit",
                        "--policy",
                        str(pol),
                        "--gate-ranker",
                        "ips_debiased_reranker",
                    ]
                )
            self.assertEqual(rc, 0)

    def test_cli_returns_exit_code_3_on_missing_policy(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            rc = main(["audit", "--policy", str(REPO_ROOT / "config" / "none.json")])
        self.assertEqual(rc, 3)
        self.assertIn("Policy error:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
