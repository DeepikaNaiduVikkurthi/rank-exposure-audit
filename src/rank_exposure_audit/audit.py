"""Paired recommendation exposure audit and multi-round feedback-loop simulator.

Evaluates baseline_cf, popularity_biased_candidate, and ips_debiased_reranker
side by side on identical logged click streams, and simulates iterative click
retraining to measure position-bias amplification over consecutive rounds.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from rank_exposure_audit.config import AuditPolicy
from rank_exposure_audit.metrics import evaluate_rankings, exposure_gini
from rank_exposure_audit.rankers import rank_all_users
from rank_exposure_audit.simulator import (
    InteractionDataset,
    dot,
    generate_dataset,
    position_propensity,
)

RANKER_NAMES = (
    "baseline_cf",
    "popularity_biased_candidate",
    "ips_debiased_reranker",
)


@dataclass(frozen=True)
class RankerAuditResult:
    """Measured accuracy, IPS debiasing, and catalog exposure metrics for one ranker."""

    ranker_name: str
    raw_ndcg_at_k: float
    ips_ndcg_at_k: float
    snips_ndcg_at_k: float
    true_ndcg_at_k: float
    exposure_gini: float
    tail_coverage_pct: float
    starved_gem_count: int
    total_hidden_gems: int
    ess_pct: float
    impressions: dict[int, int]


@dataclass(frozen=True)
class ExposureAuditReport:
    """Complete paired comparison across all three rankers on one seeded dataset."""

    policy: AuditPolicy
    num_users: int
    num_items: int
    total_interactions: int
    results: dict[str, RankerAuditResult]
    items_meta: tuple[tuple[int, str, str, bool], ...]


@dataclass(frozen=True)
class FeedbackRoundRecord:
    """Exposure Gini and long-tail coverage at one retraining round."""

    round_index: int
    naive_gini: float
    naive_tail_coverage_pct: float
    ips_gini: float
    ips_tail_coverage_pct: float


def run_exposure_audit(
    policy: AuditPolicy,
    dataset: InteractionDataset | None = None,
) -> ExposureAuditReport:
    """Run paired offline exposure audit across baseline, biased, and IPS rankers."""
    policy.validate()
    data = dataset if dataset is not None else generate_dataset(policy.simulation, seed=policy.seed)

    results: dict[str, RankerAuditResult] = {}
    for name in RANKER_NAMES:
        rankings = rank_all_users(
            data,
            name,
            top_k=policy.evaluation.top_k,
            clip_tau=policy.evaluation.propensity_clip_tau,
        )
        m = evaluate_rankings(
            data,
            rankings,
            top_k=policy.evaluation.top_k,
            clip_tau=policy.evaluation.propensity_clip_tau,
        )
        results[name] = RankerAuditResult(
            ranker_name=name,
            raw_ndcg_at_k=float(m["raw_ndcg_at_k"]),
            ips_ndcg_at_k=float(m["ips_ndcg_at_k"]),
            snips_ndcg_at_k=float(m["snips_ndcg_at_k"]),
            true_ndcg_at_k=float(m["true_ndcg_at_k"]),
            exposure_gini=float(m["exposure_gini"]),
            tail_coverage_pct=float(m["tail_coverage_pct"]),
            starved_gem_count=int(m["starved_gem_count"]),
            total_hidden_gems=int(m["total_hidden_gems"]),
            ess_pct=float(m["ess_pct"]),
            impressions=dict(m["impressions"]),  # type: ignore[arg-type]
        )

    items_meta = tuple(
        (it.index, it.item_id, it.tier, it.is_hidden_gem) for it in data.items
    )
    return ExposureAuditReport(
        policy=policy,
        num_users=len(data.users),
        num_items=len(data.items),
        total_interactions=len(data.interactions),
        results=results,
        items_meta=items_meta,
    )


def simulate_feedback_loop(
    policy: AuditPolicy,
    dataset: InteractionDataset | None = None,
) -> list[FeedbackRoundRecord]:
    """Simulate iterative click retraining to measure position-bias amplification."""
    policy.validate()
    data = dataset if dataset is not None else generate_dataset(policy.simulation, seed=policy.seed)
    rng = random.Random(policy.seed + 777)

    n_items = len(data.items)
    top_k = policy.evaluation.top_k
    tau = policy.evaluation.propensity_clip_tau
    eta = policy.simulation.position_bias_eta

    naive_clicks = [0.5 + 3.0 * it.base_popularity for it in data.items]
    naive_imps = [5.0 for _ in data.items]
    ips_num = [0.4 + 1.0 * it.true_quality for it in data.items]
    ips_den = [4.0 for _ in data.items]

    tail_indices = [it.index for it in data.items if it.tier == "tail"]
    records: list[FeedbackRoundRecord] = []

    for rnd in range(policy.evaluation.retraining_rounds):
        naive_counts = [0] * n_items
        ips_counts = [0] * n_items

        for user in data.users:
            rel_map = data.true_rel_by_user[user.index]

            naive_scored = []
            ips_scored = []
            for it in data.items:
                aff = dot(user.embedding, it.embedding)
                n_ctr = naive_clicks[it.index] / naive_imps[it.index]
                i_rel = ips_num[it.index] / ips_den[it.index]
                n_sc = 0.45 * aff + 2.60 * n_ctr + 0.80 * it.base_popularity
                naive_scored.append((n_sc, it.index))
                ips_scored.append((1.25 * aff + 1.90 * i_rel + 0.90 * it.true_quality, it.index))

            naive_scored.sort(key=lambda pair: (-pair[0], pair[1]))
            ips_scored.sort(key=lambda pair: (-pair[0], pair[1]))

            for rank, (_, item_idx) in enumerate(naive_scored[:top_k]):
                naive_counts[item_idx] += 1
                prop = position_propensity(rank, eta)
                clicked = 1 if (rng.random() < prop and rng.random() < rel_map[item_idx]) else 0
                naive_imps[item_idx] += 1.0
                naive_clicks[item_idx] += float(clicked)

            for rank, (_, item_idx) in enumerate(ips_scored[:top_k]):
                ips_counts[item_idx] += 1
                prop = position_propensity(rank, eta)
                clicked = 1 if (rng.random() < prop and rng.random() < rel_map[item_idx]) else 0
                w = 1.0 / max(prop, tau)
                ips_den[item_idx] += w
                ips_num[item_idx] += float(clicked) * w

        n_tail_cov = round(
            100.0 * sum(1 for i in tail_indices if naive_counts[i] > 0) / len(tail_indices),
            2,
        )
        i_tail_cov = round(
            100.0 * sum(1 for i in tail_indices if ips_counts[i] > 0) / len(tail_indices),
            2,
        )
        records.append(
            FeedbackRoundRecord(
                round_index=rnd,
                naive_gini=exposure_gini(naive_counts),
                naive_tail_coverage_pct=n_tail_cov,
                ips_gini=exposure_gini(ips_counts),
                ips_tail_coverage_pct=i_tail_cov,
            )
        )

    return records
