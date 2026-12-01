# ADR-003: Offline Examination-Model Boundary and Live Interleaving Requirement

## Status
Accepted

## Context
An offline recommendation simulator knows the exact examination propensity `1 / (1 + rank)^eta` and ground-truth relevance probability for every user-item pair. Production click logs have neither: true propensities must be estimated via randomized position-swap experiments, and unshown items have zero logged clicks.

## Decision
State the exact boundary between offline proof and live-traffic requirements:
1. **Verified offline:** Raw-vs-true NDCG inversion under position bias, catalog Exposure Gini and hidden-gem starvation accounting, Kish ESS collapse under aggressive IPS weights, multi-round naive-click feedback-loop lock-in, and the off-policy support violation when candidate rankers leave logging support.
2. **Requires live randomized swap / interleaving traffic:** Estimating real user examination curves (`eta`) across devices, measuring true online CTR/conversion lift for unshown long-tail items outside logging support, and verifying cold-start user engagement.
3. **Requires optional BERT / Sentence-Transformers / PyTorch weights:** Replacing synthetic latent vectors with neural semantic embeddings via `src/rank_exposure_audit/adapters.py`.

## Consequences
- Reviewers see immediately why offline IPS alone scored the highest-relevance ranker (`0.9770` True-NDCG) at only `0.1052` IPS-NDCG, and why live interleaving is mandatory for validating exploration-heavy rankers.
