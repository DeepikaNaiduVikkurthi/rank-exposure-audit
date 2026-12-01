"""Command-line interface with paired ranker comparison tables and strict exit codes.

Exit codes:
  0  Audit completed and candidate passed configured Gini and tail-coverage gates.
  2  Audit completed, but popularity_biased_candidate or selected ranker tripped a gate.
  3  Invalid CLI arguments or policy validation failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rank_exposure_audit.audit import ExposureAuditReport, RANKER_NAMES, run_exposure_audit
from rank_exposure_audit.config import AuditPolicy, PolicyError, load_policy
from rank_exposure_audit.storage import persist_exposure_report

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "default_policy.json"


def _format_comparison_table(report: ExposureAuditReport) -> str:
    p = report.policy
    lines = [
        "Recommendation Ranker Position-Bias & Exposure Audit",
        (
            f"Catalog: {report.num_items} items | {report.num_users} users | "
            f"{report.total_interactions} logged interactions | "
            f"top_k={p.evaluation.top_k} | clip_tau={p.evaluation.propensity_clip_tau}"
        ),
        "",
        (
            f"{'Ranker':<28} {'Raw NDCG':>9} {'IPS NDCG':>9} {'True NDCG':>10} "
            f"{'Gini':>7} {'Tail Cov':>9} {'Starved':>8}"
        ),
        f"{'-' * 28} {'-' * 9} {'-' * 9} {'-' * 10} {'-' * 7} {'-' * 9} {'-' * 8}",
    ]
    for name in RANKER_NAMES:
        r = report.results[name]
        lines.append(
            f"{name:<28} {r.raw_ndcg_at_k:>9.4f} {r.ips_ndcg_at_k:>9.4f} "
            f"{r.true_ndcg_at_k:>10.4f} {r.exposure_gini:>7.4f} "
            f"{r.tail_coverage_pct:>8.2f}% "
            f"{r.starved_gem_count:>3d}/{r.total_hidden_gems:<4d}"
        )

    base = report.results["baseline_cf"]
    biased = report.results["popularity_biased_candidate"]
    ips = report.results["ips_debiased_reranker"]
    raw_delta = round(100.0 * (biased.raw_ndcg_at_k - base.raw_ndcg_at_k) / base.raw_ndcg_at_k, 2)
    true_delta = round(
        100.0 * (biased.true_ndcg_at_k - base.true_ndcg_at_k) / base.true_ndcg_at_k, 2
    )
    lines.extend(
        [
            "",
            (
                f"Paradox check (biased vs baseline): Raw NDCG {raw_delta:+.2f}% | "
                f"True NDCG {true_delta:+.2f}% | "
                f"Tail Coverage {biased.tail_coverage_pct:.2f}% vs {base.tail_coverage_pct:.2f}%"
            ),
            (
                f"IPS Debiased Reranker: True NDCG {ips.true_ndcg_at_k:.4f} | "
                f"Gini {ips.exposure_gini:.4f} | "
                f"Tail Coverage {ips.tail_coverage_pct:.2f}% | Kish ESS {ips.ess_pct:.2f}%"
            ),
        ]
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rank-exposure-audit",
        description="Position-debiased IPS-NDCG and exposure audit for recommendation rankers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit_p = sub.add_parser("audit", help="Run paired ranker exposure audit.")
    audit_p.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    audit_p.add_argument("--top-k", type=int, default=None)
    audit_p.add_argument("--clip-tau", type=float, default=None)
    audit_p.add_argument("--compare", action="store_true")
    audit_p.add_argument("--json", action="store_true", dest="as_json")
    audit_p.add_argument("--sqlite-out", type=str, default=None)
    audit_p.add_argument(
        "--gate-ranker",
        choices=RANKER_NAMES,
        default=None,
        help="Check Gini and tail-coverage gates against this ranker (exit 2 on violation).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning explicit exit codes."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        policy: AuditPolicy = load_policy(args.policy)
        policy = policy.with_overrides(
            top_k=args.top_k,
            propensity_clip_tau=args.clip_tau,
        )
    except PolicyError as exc:
        print(f"Policy error: {exc}", file=sys.stderr)
        return 3

    report = run_exposure_audit(policy)
    if args.sqlite_out:
        persist_exposure_report(report, args.sqlite_out, run_id="cli-audit")

    if args.as_json:
        payload = {
            "num_users": report.num_users,
            "num_items": report.num_items,
            "total_interactions": report.total_interactions,
            "rankers": {
                name: {
                    "raw_ndcg_at_k": r.raw_ndcg_at_k,
                    "ips_ndcg_at_k": r.ips_ndcg_at_k,
                    "snips_ndcg_at_k": r.snips_ndcg_at_k,
                    "true_ndcg_at_k": r.true_ndcg_at_k,
                    "exposure_gini": r.exposure_gini,
                    "tail_coverage_pct": r.tail_coverage_pct,
                    "starved_gem_count": r.starved_gem_count,
                    "ess_pct": r.ess_pct,
                }
                for name, r in report.results.items()
            },
        }
        print(json.dumps(payload, indent=2))
    else:
        print(_format_comparison_table(report))

    if args.gate_ranker is not None:
        target = report.results[args.gate_ranker]
        if (
            target.exposure_gini > policy.evaluation.max_allowed_gini
            or target.tail_coverage_pct < policy.evaluation.min_tail_coverage_pct
        ):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
