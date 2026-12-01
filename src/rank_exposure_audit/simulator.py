"""Deterministic seeded catalog, user latent preferences, and click-log simulator.

Generates user-item interactions under the Examination Hypothesis:
  P(click | u, i, rank) = P(examine | rank) * P(relevant | u, i)
where position propensity decays as 1 / (1 + rank)^eta. A small logged
epsilon-exploration budget (15% of logged slots) ensures common support so
clipped IPS can observe long-tail hidden gems rather than suffering zero
propensity overlap.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from rank_exposure_audit.config import SimulationConfig


@dataclass(frozen=True)
class CatalogItem:
    """Single item in the recommendation catalog."""

    item_id: str
    index: int
    tier: str
    is_hidden_gem: bool
    base_popularity: float
    true_quality: float
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class UserProfile:
    """User with deterministic latent preference vector."""

    user_id: str
    index: int
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class LoggedInteraction:
    """Single historical impression and click record logged by the baseline policy."""

    user_idx: int
    item_idx: int
    logged_rank: int
    propensity: float
    true_relevance: float
    clicked: int


@dataclass(frozen=True)
class InteractionDataset:
    """Complete seeded catalog, users, true relevance table, and logged clicks."""

    items: tuple[CatalogItem, ...]
    users: tuple[UserProfile, ...]
    interactions: tuple[LoggedInteraction, ...]
    logged_by_user: dict[int, tuple[LoggedInteraction, ...]]
    true_rel_by_user: dict[int, dict[int, float]]


def _unit_vector(rng: random.Random, dim: int) -> tuple[float, ...]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw))
    if norm == 0.0:
        return (1.0,) + (0.0,) * (dim - 1)
    inv = 1.0 / norm
    return tuple(x * inv for x in raw)


def dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Compute inner product of two equal-length float tuples."""
    return sum(x * y for x, y in zip(a, b))


def position_propensity(rank: int, eta: float) -> float:
    """Compute examination probability 1 / (1 + rank)^eta for 0-indexed rank."""
    if rank < 0:
        raise ValueError("rank must be non-negative")
    return 1.0 / ((1.0 + rank) ** eta)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def generate_dataset(config: SimulationConfig, seed: int = 42) -> InteractionDataset:
    """Generate deterministic catalog, users, and position-biased click logs."""
    rng = random.Random(seed)
    n_head = max(1, int(round(config.num_items * config.head_item_share)))
    n_mid = max(1, int(round(config.num_items * config.mid_item_share)))

    items: list[CatalogItem] = []
    for idx in range(config.num_items):
        if idx < n_head:
            tier = "head"
            is_gem = False
            pop = rng.uniform(0.70, 1.00)
            quality = rng.uniform(0.32, 0.62)
        elif idx < n_head + n_mid:
            tier = "mid"
            is_gem = False
            pop = rng.uniform(0.30, 0.60)
            quality = rng.uniform(0.28, 0.68)
        else:
            tier = "tail"
            is_gem = (idx - n_head - n_mid) % 3 == 0
            pop = rng.uniform(0.02, 0.16)
            quality = rng.uniform(0.78, 0.96) if is_gem else rng.uniform(0.12, 0.42)

        items.append(
            CatalogItem(
                item_id=f"ITEM-{idx:04d}",
                index=idx,
                tier=tier,
                is_hidden_gem=is_gem,
                base_popularity=round(pop, 4),
                true_quality=round(quality, 4),
                embedding=_unit_vector(rng, config.latent_dim),
            )
        )

    users = [
        UserProfile(
            user_id=f"USER-{u:04d}",
            index=u,
            embedding=_unit_vector(rng, config.latent_dim),
        )
        for u in range(config.num_users)
    ]

    interactions: list[LoggedInteraction] = []
    logged_by_user: dict[int, tuple[LoggedInteraction, ...]] = {}
    true_rel_by_user: dict[int, dict[int, float]] = {}

    exploit_slots = max(1, int(round(config.interactions_per_user * 0.80)))
    explore_slots = config.interactions_per_user - exploit_slots

    for user in users:
        rel_map: dict[int, float] = {}
        logging_scores: list[tuple[float, int]] = []
        for item in items:
            affinity = dot(user.embedding, item.embedding)
            true_rel = _sigmoid(2.2 * affinity + 2.4 * (item.true_quality - 0.5))
            rel_map[item.index] = true_rel

            log_score = (
                1.30 * item.base_popularity
                + 0.85 * affinity
                + rng.gauss(0.0, 0.15)
            )
            logging_scores.append((log_score, item.index))

        true_rel_by_user[user.index] = rel_map
        logging_scores.sort(key=lambda pair: (-pair[0], pair[1]))

        chosen = [idx for _, idx in logging_scores[:exploit_slots]]
        remaining = [idx for _, idx in logging_scores[exploit_slots:]]
        if explore_slots > 0 and remaining:
            chosen.extend(rng.sample(remaining, min(explore_slots, len(remaining))))

        user_logs: list[LoggedInteraction] = []
        for rank, item_idx in enumerate(chosen):
            prop = position_propensity(rank, config.position_bias_eta)
            rel = rel_map[item_idx]
            clicked = 1 if (rng.random() < prop and rng.random() < rel) else 0
            rec = LoggedInteraction(
                user_idx=user.index,
                item_idx=item_idx,
                logged_rank=rank,
                propensity=prop,
                true_relevance=rel,
                clicked=clicked,
            )
            interactions.append(rec)
            user_logs.append(rec)
        logged_by_user[user.index] = tuple(user_logs)

    return InteractionDataset(
        items=tuple(items),
        users=tuple(users),
        interactions=tuple(interactions),
        logged_by_user=logged_by_user,
        true_rel_by_user=true_rel_by_user,
    )
