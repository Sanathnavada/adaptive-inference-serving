# ADR 002: contexts as a serving execution mode

Status: accepted by the owner (2026-12-24) as one of the supported execution modes; see ADR 003 for how modes are chosen. Evidence: `docs/review_p0_p3.md` section 5.

## Context

Design A01 chose one CUDA context per GPU with explicit stream slots as the default, and separate per-model processes
only as an experimental comparison. The P0.4 reproduction shows that on the local GTX 1650 (WSL2) the separate-process
arrangement isolates a critical model much better from a saturating background model: gated misses 15.6% against 42%,
uncontrolled 57% against 89%, critical execution under background 42 ms against 62 ms. Both arrangements ran the same
trace and the same models.

## Proposal

Add `contexts` as a first-class serving mode: one worker process per (device, model), each with its own CUDA context and
one credit. The controller keeps the single queue, ledger, policy and credits (design rules unchanged); a "slot" becomes a
worker process instead of a stream. `streams` and `serial` stay as comparison modes. Fixed requirement F-03 is unaffected
(it requires serial and bounded multi-stream modes and a separate-process comparison, all retained).

## Consequences

- Memory: each context costs about 300 MiB on this GPU (measured earlier: 311 MiB critical alone, 678 MiB both in the
  historical run), so the residency planner must account per-process context overhead.
- The worker protocol needs per-model workers; IPC and supervision are reused.
- P4 profiles key on mode; `contexts` profiles measure time-slice interference, which is what the historical pairs showed.
- Unknown: whether native Linux time-slicing behaves the same; P6 must repeat the comparison on the rented host.

## Alternatives

Keep streams only and rely on a smaller background batch quantum to bound critical wait: cheaper, kept as a
complementary lever, but it does not remove the 62 ms against 42 ms gap under contention locally. Dropping `streams`
in favor of `contexts` was rejected: streams may win on other hardware (ADR 003).
