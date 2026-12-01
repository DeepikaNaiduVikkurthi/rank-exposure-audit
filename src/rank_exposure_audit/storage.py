"""SQLite persistence layer applying sql/schema.sql and sql/exposure_views.sql.

Stores ranker exposure metrics and per-item impression distributions so tier
shares and hidden-gem starvation rates can be queried with standard SQL.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rank_exposure_audit.audit import ExposureAuditReport

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SCHEMA = _REPO_ROOT / "sql" / "schema.sql"
_DEFAULT_VIEWS = _REPO_ROOT / "sql" / "exposure_views.sql"


def persist_exposure_report(
    report: ExposureAuditReport,
    db_path: str | Path,
    run_id: str = "run-default",
    *,
    schema_path: Path = _DEFAULT_SCHEMA,
    views_path: Path = _DEFAULT_VIEWS,
) -> Path:
    """Persist ExposureAuditReport into SQLite and create analytical views."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        conn.executescript(views_path.read_text(encoding="utf-8"))

        created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        p = report.policy
        conn.execute("DELETE FROM item_exposures WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM ranker_metrics WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM ranker_runs WHERE run_id = ?", (run_id,))

        conn.execute(
            """
            INSERT INTO ranker_runs (
                run_id, created_utc, seed, num_users, num_items,
                total_interactions, top_k, propensity_clip_tau
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_utc,
                p.seed,
                report.num_users,
                report.num_items,
                report.total_interactions,
                p.evaluation.top_k,
                p.evaluation.propensity_clip_tau,
            ),
        )

        for res in report.results.values():
            conn.execute(
                """
                INSERT INTO ranker_metrics (
                    run_id, ranker_name, raw_ndcg_at_k, ips_ndcg_at_k,
                    snips_ndcg_at_k, true_ndcg_at_k, exposure_gini,
                    tail_coverage_pct, starved_gem_count, ess_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    res.ranker_name,
                    res.raw_ndcg_at_k,
                    res.ips_ndcg_at_k,
                    res.snips_ndcg_at_k,
                    res.true_ndcg_at_k,
                    res.exposure_gini,
                    res.tail_coverage_pct,
                    res.starved_gem_count,
                    res.ess_pct,
                ),
            )
            conn.executemany(
                """
                INSERT INTO item_exposures (
                    run_id, ranker_name, item_id, tier, is_hidden_gem, impressions
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        res.ranker_name,
                        item_id,
                        tier,
                        int(is_gem),
                        res.impressions[idx],
                    )
                    for idx, item_id, tier, is_gem in report.items_meta
                ],
            )
        conn.commit()
    finally:
        conn.close()
    return target


def query_starved_gems(db_path: str | Path, run_id: str) -> list[dict[str, Any]]:
    """Read hidden-gem starvation rows from SQL view v_starved_hidden_gems."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT ranker_name, total_hidden_gems, starved_gems, starvation_rate_pct
            FROM v_starved_hidden_gems
            WHERE run_id = ?
            ORDER BY starved_gems DESC, ranker_name ASC
            """,
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
