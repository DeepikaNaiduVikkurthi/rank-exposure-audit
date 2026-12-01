"""Position-debiased IPS-NDCG and long-tail exposure audit for recommendation rankers."""

from rank_exposure_audit.audit import (
    ExposureAuditReport,
    RankerAuditResult,
    run_exposure_audit,
    simulate_feedback_loop,
)
from rank_exposure_audit.config import AuditPolicy, PolicyError, load_policy

__version__ = "1.0.0"

__all__ = [
    "AuditPolicy",
    "ExposureAuditReport",
    "PolicyError",
    "RankerAuditResult",
    "__version__",
    "load_policy",
    "run_exposure_audit",
    "simulate_feedback_loop",
]
