# Changelog

All notable architectural milestones and measured benchmarks for `rank-exposure-audit`.

## [1.0.0] - 2026-12-02
### Added
- Committed visual evidence pipeline (`tools/generate_evidence.py`) generating `docs/banner.svg`, light-background `docs/architecture.svg`, two labeled matplotlib charts, 1280x640 OpenGraph card (`assets/social-preview.png`), terminal replay (`docs/video/demo.gif`, `docs/video/demo.mp4`, `docs/video/manifest.json`), and zero-CDN GitHub Pages explorer (`docs/index.html`).
- Three Architecture Decision Records (`ADR-001` through `ADR-003`) documenting Exposure Gini + IPS pairing, propensity clipping vs. Kish ESS, and the offline examination-model boundary.
- Full `README.md` with all 27 published metrics guarded directly by anchored phrases in `tools/check_numbers.py`.

## [0.3.0] - 2026-12-02
### Added
- `tools/collect_metrics.py`, `tools/check_numbers.py`, and `tools/check_repo_hygiene.py`.
- Cross-version Python 3.11, 3.12, and 3.13 GitHub Actions CI matrix verifying hygiene, AST lint, 73 tests, and committed receipts without optional extras.

## [0.2.0] - 2026-12-02
### Added
- 73 property-named unit tests reaching 99.45% line coverage via zero-dependency `tools/run_tests.py`.
- Three deterministic experiments (`exp1` through `exp3`) measuring the raw-vs-true NDCG paradox, IPS clipping ESS curve, and 5-round feedback-loop drift.

## [0.1.0] - 2026-12-02
### Added
- Core examination-bias click simulator (15,000 interactions, 400 items, 300 users), three rankers (`baseline_cf`, `popularity_biased_candidate`, `ips_debiased_reranker`), SQLite exposure views, validation-before-import adapters for BERT / Sentence Transformers / PyTorch, and CLI fairness gates.
### Fixed
- Added 20% logged exploration slots to `simulator.py` after observing complete zero-support collapse (`IPS-NDCG = 0.0132` on a `0.9982` True-NDCG ranker) when the logging policy had zero tail exploration.
