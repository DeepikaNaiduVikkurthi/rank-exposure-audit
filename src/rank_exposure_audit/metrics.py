"""Ranking accuracy, IPS/SNIPS debiasing, Exposure Gini, and Kish ESS metrics.

Separates raw logged NDCG@K (which rewards position-bias exploitation) from
propensity-debiased IPS-NDCG@K, true oracle relevance, catalog exposure Gini,
and Effective Sample Size (ESS).
"""

from __future__ import annotations

import math

from rank_exposure_audit.simulator import InteractionDataset


def _discount(rank: int) -> float:
    return 1.0 / math.log2(rank + 2.0)


def _idcg(gains: list[float], top_k: int) -> float:
    ordered = sorted(gains, reverse=True)[:top_k]
    return sum(g * _discount(r) for r, g in enumerate(ordered))


def exposure_gini(counts: list[int]) -> float:
    """Compute exact Gini coefficient over item exposure counts in [0, 1]."""
    n = len(counts)
    if n == 0:
        raise ValueError("counts must be non-empty")
    total = sum(counts)
    if total == 0:
        return 0.0
    ordered = sorted(counts)
    weighted_sum = sum((i + 1) * val for i, val in enumerate(ordered))
    gini = (2.0 * weighted_sum) / (n * total) - (n + 1.0) / n
    return round(max(0.0, min(1.0, gini)), 4)


def effective_sample_size_pct(weights: list[float]) -> float:
    """Compute Kish's Effective Sample Size as a percentage of sample count."""
    if not weights:
        return 0.0
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    if sum_w2 == 0.0:
        return 0.0
    ess = (sum_w * sum_w) / sum_w2
    return round(100.0 * ess / len(weights), 2)


def evaluate_rankings(
    dataset: InteractionDataset,
    rankings: dict[int, list[int]],
    *,
    top_k: int,
    clip_tau: float,
) -> dict[str, float | int | dict[int, int]]:
    """Compute raw NDCG, clipped IPS/SNIPS NDCG, True NDCG, Gini, coverage, and ESS."""
    raw_scores: list[float] = []
    ips_scores: list[float] = []
    snips_num_total = 0.0
    snips_den_total = 0.0
    true_scores: list[float] = []
    clicked_weights: list[float] = []

    impressions: dict[int, int] = {item.index: 0 for item in dataset.items}

    for user in dataset.users:
        ranked_items = rankings[user.index][:top_k]
        for item_idx in ranked_items:
            impressions[item_idx] += 1

        logs = dataset.logged_by_user[user.index]
        click_map = {rec.item_idx: rec.clicked for rec in logs}
        prop_map = {rec.item_idx: rec.propensity for rec in logs}

        # 1. Raw logged NDCG@K (uses unadjusted historical clicks).
        raw_gains_all = [float(rec.clicked) for rec in logs]
        raw_idcg = _idcg(raw_gains_all, top_k)
        if raw_idcg > 0.0:
            raw_dcg = sum(
                float(click_map.get(item_idx, 0)) * _discount(rank)
                for rank, item_idx in enumerate(ranked_items)
            )
            raw_scores.append(raw_dcg / raw_idcg)

        # 2. Clipped IPS-NDCG@K and SNIPS-NDCG@K.
        ips_gains_all: list[float] = []
        for rec in logs:
            if rec.clicked:
                w = 1.0 / max(rec.propensity, clip_tau)
                ips_gains_all.append(w)
                clicked_weights.append(w)
            else:
                ips_gains_all.append(0.0)
        ips_idcg = _idcg(ips_gains_all, top_k)
        if ips_idcg > 0.0:
            ips_dcg = 0.0
            user_w_sum = 0.0
            for rank, item_idx in enumerate(ranked_items):
                if click_map.get(item_idx, 0):
                    w = 1.0 / max(prop_map[item_idx], clip_tau)
                    ips_dcg += w * _discount(rank)
                    user_w_sum += w
            ips_scores.append(ips_dcg / ips_idcg)
            snips_num_total += ips_dcg
            snips_den_total += max(user_w_sum, 1e-9) if user_w_sum > 0 else 0.0

        # 3. Oracle True-NDCG@K over unbiased ground-truth relevance probabilities.
        rel_map = dataset.true_rel_by_user[user.index]
        true_idcg = _idcg(list(rel_map.values()), top_k)
        true_dcg = sum(
            rel_map[item_idx] * _discount(rank)
            for rank, item_idx in enumerate(ranked_items)
        )
        true_scores.append(true_dcg / true_idcg if true_idcg > 0.0 else 0.0)

    raw_ndcg = round(sum(raw_scores) / len(raw_scores), 4) if raw_scores else 0.0
    ips_ndcg = round(sum(ips_scores) / len(ips_scores), 4) if ips_scores else 0.0
    snips_ndcg = (
        round(min(1.0, snips_num_total / snips_den_total), 4)
        if snips_den_total > 0.0
        else 0.0
    )
    true_ndcg = round(sum(true_scores) / len(true_scores), 4) if true_scores else 0.0

    gini = exposure_gini([impressions[i.index] for i in dataset.items])

    tail_items = [i for i in dataset.items if i.tier == "tail"]
    exposed_tail = sum(1 for i in tail_items if impressions[i.index] > 0)
    tail_cov_pct = round(100.0 * exposed_tail / len(tail_items), 2) if tail_items else 0.0

    hidden_gems = [i for i in dataset.items if i.is_hidden_gem]
    starved_gems = sum(1 for i in hidden_gems if impressions[i.index] == 0)

    ess_pct = effective_sample_size_pct(clicked_weights)

    return {
        "raw_ndcg_at_k": raw_ndcg,
        "ips_ndcg_at_k": ips_ndcg,
        "snips_ndcg_at_k": snips_ndcg,
        "true_ndcg_at_k": true_ndcg,
        "exposure_gini": gini,
        "tail_coverage_pct": tail_cov_pct,
        "starved_gem_count": starved_gems,
        "total_hidden_gems": len(hidden_gems),
        "ess_pct": ess_pct,
        "impressions": impressions,
    }
