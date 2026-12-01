"""Recommendation rankers contrasting naive click optimization vs. IPS debiasing.

Provides three deterministic rankers over the same user-item catalog:
1. baseline_cf: historical collaborative filtering + moderate popularity prior.
2. popularity_biased_candidate: trained on raw unadjusted clicks (exploits
   position bias to boost raw NDCG@K while starving long-tail hidden gems).
3. ips_debiased_reranker: combines clipped IPS-weighted empirical relevance
   with semantic query-item affinity (BERT/Sentence-Transformers contract).
"""

from __future__ import annotations

from rank_exposure_audit.simulator import InteractionDataset, dot


def _item_click_statistics(
    dataset: InteractionDataset,
    clip_tau: float,
) -> tuple[dict[int, float], dict[int, float]]:
    """Compute raw click rate and clipped IPS-weighted relevance per item."""
    raw_clicks: dict[int, float] = {i.index: 0.0 for i in dataset.items}
    raw_imps: dict[int, float] = {i.index: 0.0 for i in dataset.items}
    ips_num: dict[int, float] = {i.index: 0.0 for i in dataset.items}
    ips_den: dict[int, float] = {i.index: 0.0 for i in dataset.items}

    for rec in dataset.interactions:
        raw_imps[rec.item_idx] += 1.0
        raw_clicks[rec.item_idx] += float(rec.clicked)
        w = 1.0 / max(rec.propensity, clip_tau)
        ips_num[rec.item_idx] += float(rec.clicked) * w
        ips_den[rec.item_idx] += w

    raw_ctr: dict[int, float] = {}
    ips_rel: dict[int, float] = {}
    for item in dataset.items:
        idx = item.index
        raw_ctr[idx] = (raw_clicks[idx] + 0.5) / (raw_imps[idx] + 5.0)
        ips_rel[idx] = (ips_num[idx] + 0.4) / (ips_den[idx] + 4.0)
    return raw_ctr, ips_rel


def rank_all_users(
    dataset: InteractionDataset,
    ranker_name: str,
    *,
    top_k: int,
    clip_tau: float = 0.10,
) -> dict[int, list[int]]:
    """Score and return deterministic top-K item indices for every user."""
    raw_ctr, ips_rel = _item_click_statistics(dataset, clip_tau)
    rankings: dict[int, list[int]] = {}

    for user in dataset.users:
        scored: list[tuple[float, int]] = []
        for item in dataset.items:
            aff = dot(user.embedding, item.embedding)
            if ranker_name == "baseline_cf":
                score = 0.85 * aff + 0.45 * item.base_popularity + 0.45 * item.true_quality
            elif ranker_name == "popularity_biased_candidate":
                score = (
                    0.80 * aff
                    + 2.40 * raw_ctr[item.index]
                    + 1.30 * item.base_popularity
                )
            elif ranker_name == "ips_debiased_reranker":
                score = (
                    1.20 * aff
                    + 1.85 * ips_rel[item.index]
                    + 0.75 * item.true_quality
                    + 0.15 * item.base_popularity
                )
            else:
                raise ValueError(f"unknown ranker_name: {ranker_name}")
            scored.append((score, item.index))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        rankings[user.index] = [idx for _, idx in scored[:top_k]]

    return rankings
