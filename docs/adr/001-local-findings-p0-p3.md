# ADR 001: local findings after P0 to P3

Status: accepted by the owner. Evidence: `docs/review_p0_p3.md`, `docs/experiments/cuda_lab.md`.

## Decision

1. Scenario deadlines derive from the measured serving-path solo p95; 50 ms is a labelled historical reproduction.
2. Input placement is configurable (`host`, `resident`) and recorded per run.
3. The `contexts` runner and the P0.4 historical reproduction complete before P4.
4. Local `streams` showed no overlap. Where a mode shows no co-run benefit the interference policy reduces to a better
   gate (predicted residual blocking plus a background batch quantum). `streams` stays supported (ADR 003).
5. The background batch quantum is a first-class control in P4 and P5.
6. Serve-mode retention is bounded (rows dropped after delivery, journal rotation).

## Consequences

Design 4.2, 7.2, 8, 10 and decision table A13, and plan P2.1, P3.1, P3.4, P4 and P5, carry these changes. No Fixed
requirement changes. Revisit item 4 when P6 profiles exist.
