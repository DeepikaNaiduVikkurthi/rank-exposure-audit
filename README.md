<p align="center">
  <img src="docs/banner.svg" alt="rank-exposure-audit: Position-Debiased IPS-NDCG and Long-Tail Exposure Audit" width="100%">
</p>

<p align="center">
  <a href="https://github.com/deepikanaiduv/rank-exposure-audit/actions/workflows/ci.yml"><img src="https://github.com/deepikanaiduv/rank-exposure-audit/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
  <a href="https://deepikanaiduv.github.io/rank-exposure-audit/"><img src="https://img.shields.io/badge/Interactive_Explorer-GitHub_Pages-38bdf8" alt="Interactive Explorer"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20|%203.12%20|%203.13-3776ab" alt="Python Versions">
  <img src="https://img.shields.io/badge/Tests-73_passed-22c55e" alt="Tests">
  <img src="https://img.shields.io/badge/Line_Coverage-99.45%25-16a34a" alt="Line Coverage">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b" alt="MIT License"></a>
</p>

<p align="center">
  <strong>Position-debiased IPS-NDCG, Exposure Gini, and long-tail starvation auditing for recommendation rankers: exposes when a higher offline NDCG@10 model quietly degrades true relevance and locks out the catalog tail.</strong>
</p>

## The structural impossibility

Offline ranking metrics (`NDCG@K`, `MAP`, `Recall@K`) treat historical click logs as unbiased relevance labels. Because users examine top-ranked slots far more often than lower slots, raw offline metrics structurally **cannot** answer three production questions:

1. Did a candidate ranker gain raw `NDCG@10` by predicting true user relevance, or by exploiting historical position bias and amplifying head popularity?
2. How many high-relevance long-tail items ("hidden gems") receive **zero top-10 impressions** under the new ranker, and how quickly does naive click retraining lock in exposure concentration?
3. When a debiased reranker promotes long-tail items outside the logging policy's support, how much does offline IPS-NDCG under-score it, and how much Effective Sample Size (ESS) does aggressive propensity clipping destroy?

## The uncomfortable numbers

On the seeded **400 catalog items**, **300 users**, and **15,000 logged interactions** benchmark (`top_k=10`, `clip_tau=0.10`, **80 hidden gems**):

- **The Raw-NDCG Paradox:** `popularity_biased_candidate` wins **+20.56% raw NDCG@10** (**biased raw NDCG@10 of 0.5372** vs. **baseline raw NDCG@10 of 0.4456**), yet suffers **-15.07% true NDCG@10** (**biased True-NDCG@10 of 0.7596** vs. **baseline True-NDCG@10 of 0.8944**), spikes Exposure to a **Gini of 0.9315** (vs. **baseline Gini of 0.7068**), collapses tail coverage from **35.83% baseline tail coverage** to `0.0%`, and **starves all 80/80 hidden gems**.
- **The Off-Policy Support Trap (unflattering to offline IPS itself):** `ips_debiased_reranker` delivers **0.9770 True-NDCG@10**, an **IPS Gini of 0.6856**, and **46.25% tail coverage** with `0/80` starved gems, yet receives an **offline IPS-NDCG@10 of 0.1052** (a **support gap of 0.8718**) because 95%+ of long-tail hidden gems lack logged impressions for individual users. Offline IPS cannot validate rankers that step outside logging support.
- **Propensity Clipping Cost:** Lowering clip floor `tau` from `0.50` (**93.48% ESS at tau=0.50**) to `0.02` collapses sample efficiency to **36.2% ESS at tau=0.02** (compared to **64.69% ESS at tau=0.10**).

Credibility receipt: **73 tests** passing at **99.45% line coverage**, zero mandatory runtime dependencies, and all 27 figures are re-verified directly against this document by `tools/check_numbers.py` in CI.

## Quickstart

Prerequisites: Python 3.11+ and `make` (no API keys, no GPU, no network required).

```bash
git clone https://github.com/deepikanaiduv/rank-exposure-audit.git
cd rank-exposure-audit
python3 -m pip install --no-deps -e .

# Reproduce the paired ranker paradox table in one command
PYTHONPATH=src python3 -m rank_exposure_audit.cli audit --compare

# Run full offline verification: hygiene, AST lint, 73 tests + coverage, and README receipts
make verify
```

## 1. The raw-NDCG vs. exposure paradox (Exp 1)

| Ranker | Raw NDCG@10 | IPS NDCG@10 | SNIPS NDCG@10 | True NDCG@10 | Exposure Gini | Tail Coverage | Starved Gems |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_cf` | 0.4456 | 0.2877 | 0.4849 | 0.8944 | 0.7068 | 35.83% | 0 / 80 |
| `popularity_biased_candidate` | 0.5372 | 0.3554 | 0.4832 | 0.7596 | 0.9315 | 0.00% | 80 / 80 |
| `ips_debiased_reranker` | 0.1639 | 0.1052 | 0.4127 | 0.9770 | 0.6856 | 46.25% | 0 / 80 |

Why this matters: gating solely on raw offline NDCG@10 ships `popularity_biased_candidate` (+20.56% raw lift) and silently kills 100% of long-tail discovery. Pairing exposure gates (`--gate-ranker popularity_biased_candidate`) exits with code `2` before rollout.

## 2. Propensity clipping bias-variance trade-off (Exp 2)

Unclipped IPS weights (`1 / propensity`) explode in lower ranks, destroying Kish's Effective Sample Size (ESS). Sweeping `clip_tau` prices sample efficiency against estimator bias (see [ADR-002](docs/adr/ADR-002-propensity-clipping-and-ess-tradeoff.md)):

| Clip Floor (`tau`) | Max IPS Weight | Kish ESS | Baseline IPS-NDCG | Biased IPS-NDCG | Reranker True-NDCG | Reranker Gini |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.02 | 50.0x | 36.20% | 0.2559 | 0.3149 | 0.9784 | 0.6905 |
| 0.05 | 20.0x | 50.90% | 0.2670 | 0.3297 | 0.9777 | 0.6859 |
| 0.10 | 10.0x | 64.69% | 0.2877 | 0.3554 | 0.9770 | 0.6856 |
| 0.20 | 5.0x | 78.29% | 0.3218 | 0.3979 | 0.9768 | 0.6830 |
| 0.35 | 2.86x | 88.32% | 0.3584 | 0.4416 | 0.9764 | 0.6839 |
| 0.50 | 2.0x | 93.48% | 0.3855 | 0.4719 | 0.9768 | 0.6861 |

## 3. Five-round retraining feedback-loop drift (Exp 3)

Simulating five consecutive offline retraining cycles shows how click feedback loops compound exposure inequality over time:

| Round | Naive Click Gini | Naive Tail Coverage | IPS-Debiased Gini | IPS Tail Coverage |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.8737 | 0.00% | 0.7690 | 57.50% |
| 1 | 0.8960 | 0.00% | 0.8085 | 49.17% |
| 2 | 0.9175 | 0.00% | 0.8244 | 39.17% |
| 3 | 0.9217 | 0.00% | 0.8273 | 38.75% |
| 4 | 0.9231 | 0.00% | 0.8314 | 37.08% |

By Round 4, **naive Gini reaches 0.9231** at `0.0%` tail coverage while **IPS Gini stays at 0.8314** with a **37.08 pp tail-coverage advantage**. Notice the honest caveat: even IPS retraining drifts upward (`0.7690 -> 0.8314`) without fresh online exploration.

## Bug the measurement found during this build

In the initial simulator (`v0.1.0` draft), the historical logging policy selected the top 50 popularity-weighted items with zero exploration (`epsilon = 0`). When `ips_debiased_reranker` promoted high-relevance long-tail gems, **zero** of those items existed in individual users' logged 50 impressions, collapsing `IPS-NDCG@10` to `0.0132` on a `0.9982` True-NDCG ranker. Adding a 20% logged exploration slate (`simulator.py`) lifted IPS-NDCG to `0.1052` while proving quantitatively why off-policy support overlap remains the binding constraint for long-tail evaluation (see [ADR-003](docs/adr/ADR-003-offline-examination-model-boundary.md)).

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="rank-exposure-audit Architecture" width="100%">
</p>

```mermaid-source
flowchart LR
  S[Examination-Bias Simulator<br/>400 Items / 300 Users / 15k Logs] --> R1[baseline_cf]
  S --> R2[popularity_biased_candidate]
  S --> R3[ips_debiased_reranker]
  R1 & R2 & R3 --> M[Metrics Engine<br/>Raw/IPS/SNIPS/True NDCG, Gini, ESS]
  M --> G[Fairness Gate CLI<br/>Exit 0 / 2 / 3]
  M --> DB[SQLite Views<br/>v_tier_exposure_share & v_starved_hidden_gems]
```

## Evidence and interactive explorer

- **Interactive GitHub Pages Explorer:** Open [`docs/index.html`](https://deepikanaiduv.github.io/rank-exposure-audit/) for a zero-CDN browser explorer backed by the committed experiment JSONs.

<p align="center">
  <img src="docs/charts/ranker_paradox.png" alt="Raw NDCG vs True NDCG and Exposure Gini Paradox" width="49%">
  <img src="docs/charts/feedback_loop_drift.png" alt="5-Round Retraining Feedback Loop Exposure Drift" width="49%">
</p>

<p align="center">
  <img src="docs/video/demo.gif" alt="Terminal replay of rank-exposure-audit CLI and receipts check" width="90%">
</p>

*The GIF above is a deterministic replay of real captured stdout paced by measured execution ([MP4 version](docs/video/demo.mp4), [command manifest with exit codes](docs/video/manifest.json)).*

## What this cannot measure

Documented in full in [ADR-003](docs/adr/ADR-003-offline-examination-model-boundary.md):

- **Verified offline:** Raw-vs-true NDCG inversion, Exposure Gini and hidden-gem starvation, Kish ESS variance collapse under aggressive IPS clipping, multi-round naive-click lock-in, and off-policy support gaps.
- **Requires live randomized swap / interleaving traffic:** Estimating real user examination curves (`eta`) across devices and measuring true online CTR/conversion lift on unshown tail items outside logging support.
- **Requires optional BERT / Sentence-Transformers / PyTorch weights:** Replacing synthetic latent vectors with neural semantic embeddings via `src/rank_exposure_audit/adapters.py`.

## Layout, exit codes, and reproduction

```text
rank-exposure-audit/
├── config/default_policy.json   # Catalog, position-bias eta, clip_tau, fairness gates
├── sql/                         # SQLite schema + v_tier_exposure_share & v_starved_hidden_gems
├── src/rank_exposure_audit/     # Zero-dep core, CLI, SQLite store, BERT/ST/PyTorch adapters
├── experiments/                 # 3 deterministic experiments writing docs/experiments/*.json
├── tests/                       # 73 property-named tests (99.45% line coverage)
├── tools/                       # AST linter, coverage runner, receipts, hygiene, evidence gen
└── docs/                        # Committed SVGs, charts, replay, 3 ADRs, metrics, Pages explorer
```

CLI exit codes (`python3 -m rank_exposure_audit.cli audit`):
- `0`: Audit completed and passed configured Gini and tail-coverage gates.
- `2`: Selected `--gate-ranker` violated `max_allowed_gini` or `min_tail_coverage_pct`.
- `3`: Invalid CLI arguments or policy validation failure.

Make targets: `make hygiene`, `make lint`, `make test`, `make experiments`, `make receipts`, `make evidence`, and `make verify`.

## Tech stack and Architecture Decision Records

| Component | Role in `rank-exposure-audit` | Why chosen here |
| --- | --- | --- |
| Python 3.11+ stdlib | Examination simulator, IPS/SNIPS, Gini, Kish ESS | Deterministic zero-dependency execution across Python 3.11 to 3.13 |
| SQLite + SQL views | Tier impression shares and hidden-gem starvation queries | Portable relational views (`sql/exposure_views.sql`) for BI audits |
| Optional adapters (`adapters.py`) | BERT cross-encoder, Sentence Transformers, PyTorch two-tower | Validation-before-import contracts verified without GPU wheels |
| `tools/run_tests.py` + `check_lint.py` | 73 property tests, AST coverage, 100-char lint | Air-gapped JUnit XML and coverage reporting |
| Matplotlib + Pillow + ffmpeg | Paradox & drift charts, social card, terminal replay | Regenerable evidence synced directly to `docs/metrics.json` |

ADRs:
- [ADR-001: Pair Exposure Gini and IPS-NDCG With Raw NDCG@K](docs/adr/ADR-001-ips-and-exposure-gini-over-raw-ndcg.md)
- [ADR-002: Propensity Clipping and Kish Effective Sample Size Accounting](docs/adr/ADR-002-propensity-clipping-and-ess-tradeoff.md)
- [ADR-003: Offline Examination-Model Boundary and Live Interleaving Requirement](docs/adr/ADR-003-offline-examination-model-boundary.md)

## The Pivot and future work

**Intentionally out of scope (The Pivot):** Online multi-armed bandit exploration (Thompson Sampling / LinUCB) is excluded from v1 because this tool audits rankers *before* deployment. Trigger condition to add an online exploration policy: when `ips_support_paradox_gap` exceeds `0.30` on production candidate audits, proving historical logs lack support for new long-tail rankers.

Next steps for v2:
- Add doubly-robust (DR) off-policy estimation combining an imputed reward model with clipped IPS to narrow variance on low-support tail items.
- Plug `adapters.score_pairs_with_bert_reranker` into a shadow-log replay pipeline on real catalog text.
- First metric to watch in production: weekly `starved_gem_count` and `exposure_gini` alongside online interleaving win rate.
