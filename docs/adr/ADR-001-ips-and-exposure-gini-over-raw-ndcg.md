# ADR-001: Pair Exposure Gini and IPS-NDCG With Raw NDCG@K

## Status
Accepted

## Context
Offline recommendation evaluation routinely gates candidate rankers on raw logged NDCG@K computed over historical clicks. Because historical clicks are generated under steep position bias (users examine rank 1 far more often than rank 20), a candidate ranker that mimics the historical popularity distribution scores higher raw NDCG@K even while starving high-relevance long-tail items.

## Decision
Every evaluation report computes four coupled dimensions side by side:
1. Raw logged NDCG@K (exposing what standard offline eval sees).
2. Clipped IPS-NDCG@K and SNIPS-NDCG@K (propensity-adjusted off-policy estimates).
3. Catalog Exposure Gini, Long-Tail Coverage@K, and Hidden-Gem Starvation Count.
4. Multi-round feedback-loop drift when retraining on naive clicks vs. IPS-weighted clicks.

## Consequences
- Surfacing a candidate that gains +20.56% raw NDCG@10 while collapsing long-tail coverage to 0% and starving 80/80 hidden gems trips the exposure gate (`exit 2`) before deployment.
- Also surfaces the off-policy support violation: when an IPS-debiased reranker promotes long-tail items outside the logging policy's support, even offline IPS-NDCG under-scores it, proving why exposure metrics and live interleaving must complement off-policy estimators.
