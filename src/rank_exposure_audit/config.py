"""Policy schema, JSON loading, and boundary validation for exposure audits.

Keeps catalog sizing, position-bias decay, IPS clipping floor, and exposure
fairness gates in config/default_policy.json rather than hardcoded in modules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


class PolicyError(ValueError):
    """Raised when an exposure audit policy violates an invariant."""


@dataclass(frozen=True)
class SimulationConfig:
    """Catalog, user population, and examination-bias parameters."""

    num_users: int = 300
    num_items: int = 400
    interactions_per_user: int = 50
    head_item_share: float = 0.15
    mid_item_share: float = 0.25
    position_bias_eta: float = 1.15
    latent_dim: int = 12


@dataclass(frozen=True)
class EvaluationConfig:
    """Top-K depth, IPS clipping floor, exposure gates, and feedback rounds."""

    top_k: int = 10
    propensity_clip_tau: float = 0.10
    max_allowed_gini: float = 0.72
    min_tail_coverage_pct: float = 25.0
    retraining_rounds: int = 5


@dataclass(frozen=True)
class AuditPolicy:
    """Complete, validated configuration for an exposure audit."""

    seed: int = 42
    simulation: SimulationConfig = SimulationConfig()
    evaluation: EvaluationConfig = EvaluationConfig()

    def validate(self) -> None:
        """Validate all policy constraints before simulation starts."""
        if self.seed < 0:
            raise PolicyError("seed must be non-negative")
        s = self.simulation
        if s.num_users < 10:
            raise PolicyError("num_users must be at least 10")
        if s.num_items < 20:
            raise PolicyError("num_items must be at least 20")
        if s.interactions_per_user < 10 or s.interactions_per_user > s.num_items:
            raise PolicyError(
                "interactions_per_user must be between 10 and num_items"
            )
        if not (0.05 <= s.head_item_share <= 0.5):
            raise PolicyError("head_item_share must be in [0.05, 0.5]")
        if not (0.05 <= s.mid_item_share <= 0.5):
            raise PolicyError("mid_item_share must be in [0.05, 0.5]")
        if s.head_item_share + s.mid_item_share >= 0.90:
            raise PolicyError("head_item_share + mid_item_share must leave >= 10% tail")
        if not (0.0 <= s.position_bias_eta <= 3.0):
            raise PolicyError("position_bias_eta must be in [0.0, 3.0]")
        if s.latent_dim < 4 or s.latent_dim > 128:
            raise PolicyError("latent_dim must be between 4 and 128")

        e = self.evaluation
        if e.top_k < 1 or e.top_k > s.interactions_per_user:
            raise PolicyError("top_k must be between 1 and interactions_per_user")
        if not (0.005 <= e.propensity_clip_tau <= 1.0):
            raise PolicyError("propensity_clip_tau must be in [0.005, 1.0]")
        if not (0.1 <= e.max_allowed_gini <= 1.0):
            raise PolicyError("max_allowed_gini must be in [0.1, 1.0]")
        if not (0.0 <= e.min_tail_coverage_pct <= 100.0):
            raise PolicyError("min_tail_coverage_pct must be in [0.0, 100.0]")
        if e.retraining_rounds < 1 or e.retraining_rounds > 20:
            raise PolicyError("retraining_rounds must be between 1 and 20")

    def with_overrides(
        self,
        *,
        seed: int | None = None,
        top_k: int | None = None,
        propensity_clip_tau: float | None = None,
        position_bias_eta: float | None = None,
    ) -> AuditPolicy:
        """Return a validated copy with selected parameters overridden."""
        new_sim = replace(
            self.simulation,
            position_bias_eta=(
                position_bias_eta
                if position_bias_eta is not None
                else self.simulation.position_bias_eta
            ),
        )
        new_eval = replace(
            self.evaluation,
            top_k=top_k if top_k is not None else self.evaluation.top_k,
            propensity_clip_tau=(
                propensity_clip_tau
                if propensity_clip_tau is not None
                else self.evaluation.propensity_clip_tau
            ),
        )
        updated = replace(
            self,
            seed=seed if seed is not None else self.seed,
            simulation=new_sim,
            evaluation=new_eval,
        )
        updated.validate()
        return updated


def _require_dict(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key, {})
    if not isinstance(val, dict):
        raise PolicyError(f"policy section '{key}' must be a JSON object")
    return val


def load_policy(path: str | Path) -> AuditPolicy:
    """Load and validate an AuditPolicy from a JSON file."""
    p = Path(path)
    if not p.is_file():
        raise PolicyError(f"policy file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyError(f"invalid JSON in policy file: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyError("policy root must be a JSON object")

    try:
        policy = AuditPolicy(
            seed=int(raw.get("seed", 42)),
            simulation=SimulationConfig(**_require_dict(raw, "simulation")),
            evaluation=EvaluationConfig(**_require_dict(raw, "evaluation")),
        )
    except TypeError as exc:
        raise PolicyError(f"unexpected field in policy JSON: {exc}") from exc

    policy.validate()
    return policy
