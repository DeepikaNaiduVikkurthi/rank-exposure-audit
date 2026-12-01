-- Analytical SQL views for tier exposure share and hidden-gem starvation audits.

CREATE VIEW IF NOT EXISTS v_tier_exposure_share AS
SELECT
    run_id,
    ranker_name,
    tier,
    COUNT(*) AS catalog_items,
    SUM(CASE WHEN impressions > 0 THEN 1 ELSE 0 END) AS exposed_items,
    SUM(impressions) AS total_impressions,
    ROUND(
        100.0 * SUM(impressions) / NULLIF(
            (SELECT SUM(impressions) FROM item_exposures e2
             WHERE e2.run_id = e1.run_id AND e2.ranker_name = e1.ranker_name),
            0
        ),
        2
    ) AS impression_share_pct
FROM item_exposures e1
GROUP BY run_id, ranker_name, tier;

CREATE VIEW IF NOT EXISTS v_starved_hidden_gems AS
SELECT
    run_id,
    ranker_name,
    COUNT(*) AS total_hidden_gems,
    SUM(CASE WHEN impressions = 0 THEN 1 ELSE 0 END) AS starved_gems,
    ROUND(
        100.0 * SUM(CASE WHEN impressions = 0 THEN 1 ELSE 0 END) / COUNT(*),
        2
    ) AS starvation_rate_pct
FROM item_exposures
WHERE is_hidden_gem = 1
GROUP BY run_id, ranker_name;
