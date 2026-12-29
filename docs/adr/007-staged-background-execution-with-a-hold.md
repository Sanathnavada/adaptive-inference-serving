# ADR 007: staged background execution with a hold

Status: accepted (2026-12-26) as an option; the outcome is recorded in `docs/experiments/p5_4_results.md` once the comparison has run. Evidence so far: `docs/experiments/p5_4_design.md` (mechanism probe), `p5_research.md` ("Second look after P6").

## Context

The strict gate keeps background work out while critical work is queued or running, but it never interrupts a background batch
that is already on the GPU, so a critical request that arrives then waits for the rest of that batch (about 45 ms for a
ResNet-50 batch of 8 on the GTX 1650). Systems that beat static limits in the literature (Berth, LithOS, Orion, Tally) cut
that wait below the framework, by holding or slicing individual kernels; that needs a layer under PyTorch and is out of
reach here. The same idea works one level up: run a background batch as a few stages of consecutive layers and decide between
stages whether to launch the next.

## Decision

1. A worker can run batches of configured traffic classes (default background) as stages. The model is split into units
   (ResNet-50 residual blocks, MobileNet feature blocks, encoder layers) that share its weights; at warm-up each unit is timed
   and consecutive units are grouped into the configured number of stages of about equal time (`runtime/stages.py`).
   A staged forward pass equals the whole forward pass (GPU test per model).
2. The controller sends the worker a `HOLD` message with a boolean. The scheduler sets it per device: on while a critical
   batch is running there, or critical work is queued and has a free slot to start in; off otherwise. Changes only, resent
   after a restart or a full mailbox, journaled as `hold` records. While on, a staged batch does not launch its next stage.
3. The worker keeps one new piece of state, the hold flag, and still has no queue and no policy. A held batch resumes by
   itself after `hold_max_ms` (journaled as a forced release), so a lost or stuck hold cannot starve background work or leak
   a credit. One command per slot, closed accounting and single-writer rules are unchanged.
4. Off by default (`[staging]` in the run config). Not allowed in `serial` mode, where a held batch would keep the only credit.
   `lookahead_stages` (default 0) is how many stages stay queued on the GPU beyond the running one; a hold takes effect after
   at most 1 plus that many stages. The probe on the laptop GPU showed lookahead 1 gives no gain there (the queued stage
   still runs); it stays a supported option for devices where idle gaps between stages cost more than the extra wait.
5. `batch_done` records and `batches.csv` carry `stages`, `hold_ms` and `forced_releases`.

## Consequences and limits

- The rule "workers only execute" now has one exception, the hold flag, which only delays launching and never changes what runs.
- Staging adds gaps between stages (about 4% on a solo background batch here) and cannot recall work already queued on the GPU.
- Work in the fake simulation (`adaptive-inference-serving run` without a GPU) does not model staging and refuses it; the live runner with the fake
  backend does model it.
- Whether the hold lets the gate use a larger cap at the same misses is decided by P5.4 under pre-registered rules, not here.

## Outcome

Decided under the pre-registered rules in `docs/experiments/p5_4_results.md`. On the shifting load staged cap 4 beat the best fixed cap
(about 10% more background at no more misses); on the phased load the effect was mixed, and on the steady load unstaged cap 4 was
at least as good as any staged setting. The hold limit expired a few dozen times per campaign. Staging stays an option, off by default.
