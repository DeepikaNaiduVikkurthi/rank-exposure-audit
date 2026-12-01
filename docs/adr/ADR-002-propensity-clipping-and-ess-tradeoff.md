# ADR-002: Propensity Clipping and Kish Effective Sample Size Accounting

## Status
Accepted

## Context
Unclipped Inverse Propensity Scoring weights every click by `1 / propensity`. At rank 50 with `eta = 1.15`, a single click receives a weight above 90x, allowing a handful of noisy tail clicks to dominate the entire estimator. Conversely, setting a high clip floor (`tau = 0.50`) caps variance at the cost of re-introducing position bias.

## Decision
Clip all IPS weights at `1 / max(propensity, tau)` (default `tau = 0.10`, max weight `10.0x`), report Self-Normalized IPS (SNIPS) alongside Horvitz-Thompson IPS, and publish **Kish's Effective Sample Size (ESS %)** next to every IPS score so variance loss is priced explicitly.

## Consequences
- Experiment 2 quantifies the exact trade-off: lowering `tau` from `0.50` to `0.02` drops Kish ESS from 93.48% to 36.2%, while `tau = 0.10` preserves 64.69% ESS.
- Teams cannot claim an unbiased IPS estimate without exposing how much effective sample size was sacrificed to achieve it.
