-- Schema for storing recommendation ranker exposure audits and item impression distributions.

CREATE TABLE IF NOT EXISTS ranker_runs (
    run_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    seed INTEGER NOT NULL,
    num_users INTEGER NOT NULL,
    num_items INTEGER NOT NULL,
    total_interactions INTEGER NOT NULL,
    top_k INTEGER NOT NULL,
    propensity_clip_tau REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS ranker_metrics (
    run_id TEXT NOT NULL,
    ranker_name TEXT NOT NULL,
    raw_ndcg_at_k REAL NOT NULL,
    ips_ndcg_at_k REAL NOT NULL,
    snips_ndcg_at_k REAL NOT NULL,
    true_ndcg_at_k REAL NOT NULL,
    exposure_gini REAL NOT NULL,
    tail_coverage_pct REAL NOT NULL,
    starved_gem_count INTEGER NOT NULL,
    ess_pct REAL NOT NULL,
    PRIMARY KEY (run_id, ranker_name),
    FOREIGN KEY (run_id) REFERENCES ranker_runs(run_id)
);

CREATE TABLE IF NOT EXISTS item_exposures (
    run_id TEXT NOT NULL,
    ranker_name TEXT NOT NULL,
    item_id TEXT NOT NULL,
    tier TEXT NOT NULL,
    is_hidden_gem INTEGER NOT NULL,
    impressions INTEGER NOT NULL,
    PRIMARY KEY (run_id, ranker_name, item_id),
    FOREIGN KEY (run_id) REFERENCES ranker_runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_item_exp_tier
    ON item_exposures (run_id, ranker_name, tier);
