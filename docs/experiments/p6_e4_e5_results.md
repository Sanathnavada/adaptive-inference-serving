# P6 two-GPU results: routing, background caps, stream priority, contexts and MPS (2x RTX 3090, native Linux VM, streams and contexts modes)

Question. On two RTX 3090, does anything beat a fixed, calibration-chosen cap on background work (the P5 baseline), and which execution mode and priority settings matter?
Every rule was written before the held-out runs (`p6_e4_design.md`); policies share models, mode, batch bounds, trace and deadlines. Streams and contexts modes, large-batch
registry, both cards loaded with every model. Raw runs and reports: `~/archives/gpulab/p6_host_2026-12-26` (`e4/`, `host_out/`). Reproduce a table with
`scripts/reports/p5_3_report.py DIR --floor scenario=percent --verdict`; caps are chosen by `scripts/reports/p6_e4_select.py`.

## Most scenarios could not separate the policies

The 3090 runs these models several times faster than the laptop and leaves SMs idle (`p6_host_profiles.md`, Nsight section). Four scenarios were calibrated and then
dropped because every setting, including the critical stream alone, missed 0.0% of deadlines on every seed: the steady 240 per second at 50 ms (kept as a held-out
comparison, below), the phased 60, 300, 60 at 80 ms, the same at 60 ms, and a 60, 340, 60 phased load at 100 ms (all MobileNetV3, ResNet-50 background). In those the caps differ
only in background work (cap 8 about 1200 samples per second, cap 4 about 880, cap 16 about 770 on the phased loads), so the selection rule picks the cap with the most background.
The chain stops before held-out runs when no cap misses anything, so no held-out time went to them. These are properties of this device and these loads, not evidence about
tighter hardware or heavier traffic.
The flat scenarios stay in the repository so their calibration can be reproduced: `p6_dual_phased`, `p6_dual_phased_tight` and `p6_dual_phased_hot` (each with a `_floor` twin) and `p6_floor_r60` to `r240`,
run by the suites `p6_e4_cal_*` and `p6_e4_floor_*` (phased, tight and hot) and `p6_floor_streams`. The scenarios that separated policies are `p6_dual_r240_d50` (steady, held-out) and `p6_dual_resnet`.

## Steady 240 per second, 50 ms, held-out seeds 18000 to 18004 (both modes)

Every policy missed 0.0% (a few 0.1%): round robin, least work, uncontrolled, cap 8 (the chosen cap) and adaptive all meet the deadline. By background work, cap 8 is ahead of
every alternative: streams adaptive -20%, least work -25%, round robin -25%, uncontrolled -26%; contexts adaptive -19%, least work -15%, round robin -16%, uncontrolled -29%.
Verdict by the written rule: every alternative loses to cap 8 (same misses, less background work).

## ResNet-50 critical stream, 30, 100, 30 per second at 80 ms (16-sample requests), transformer background, streams mode, held-out seeds 18800 to 18804

This is the first scenario where background work costs deadlines (critical-only floor 0.1% on calibration seeds). Cap 16 was chosen on calibration seeds 17800 and 17801 (caps 4, 8
and 16 missed about 0.7% each; background 2236, 3976 and 4659 samples per second).

| policy | critical miss %, median (min to max) | background samples per second, median |
|---|---|---|
| cap 16 (chosen) | 0.0 (0.0 to 4.4) | 4748 |
| adaptive | 0.0 (0.0 to 4.2) | 4529 |
| least work | 1.5 (0.0 to 5.9) | 3293 |
| round robin | 1.5 (0.0 to 5.9) | 3254 |
| uncontrolled | 5.7 (3.5 to 8.3) | 3706 |

Cap 16 is at the floor: the critical stream alone on the same five seeds misses 0.0, 0.0, 0.3, 4.1 and 0.0 (seed 18803 is a harder arrival pattern for the critical stream by itself), and cap 16
misses 0.0, 0.0, 0.3, 4.4 and 0.0. Adaptive and cap 16 are "no clear difference" on the rule (adaptive gives up about 5% of the background work, lower in 2 of 5 seeds on misses); round robin,
least work and uncontrolled lose (more misses, 22 to 31% less background work).

## E5: stream priority, contexts mode and MPS (same scenario, seeds 18800 to 18804)

Under the cap 16 gate none of them changes anything (misses within 0.3 points per seed, background within 1.4%): the gate keeps background batches away from waiting critical work,
so priority and process separation have nothing to arbitrate. With an ungated background, where co-running happens:

| setting (policy uncontrolled) | critical miss %, median | background samples per second | difference |
|---|---|---|---|
| streams, default priority | 5.7 | 3706 | reference |
| streams, critical on highest priority (-3) | 3.1 | 3580 | 2.1 points fewer misses in 5 of 5 seeds, background -3% |
| contexts, no MPS | 15.5 | 3548 | 7.3 points more misses than streams, in 5 of 5 seeds |
| contexts, MPS daemon running | 4.1 | 3710 | 8.4 points fewer misses than contexts in 5 of 5 seeds, 1 point fewer than streams |

Reading: stream priority works as ADR 003 predicted once the card has leftover SMs. Separate processes without MPS time-slice the card and lose badly; MPS removes that and makes contexts mode
competitive. Neither is needed when a gate already controls co-running, which says the modes matter for policies that co-run on purpose (the interference policy), not for the gated baseline.

## Contexts mode held-out, with its own calibration (seeds 18800 to 18804)

Contexts mode got its own critical-only floor (0.06%) and cap calibration on the ResNet scenario (caps 4, 8 and 16 again missed about 0.7% each; cap 16 gave the most background). Held-out, with no MPS: cap 16 median 0.0% misses
(min 0.0, max 4.5; the 4.5 is seed 18803, which the critical stream misses 4.1% on by itself) and 4645 background samples per second; adaptive 0.1% and 4441 (no clear difference from cap 16); least work 1.7% and 3257;
round robin 1.7% and 3202; uncontrolled 14.6% (6.7 to 16.1) and 3543. Same ordering as streams mode, and an ungated background is much worse here (it was 5.7% in streams mode).

## E6 and E7: levers for a co-running background (uncontrolled policy, same scenario and seeds, one change each)

| setting | critical miss %, median | background samples per second | against its reference |
|---|---|---|---|
| streams, background batches bounded at 8 samples (default 32) | 3.7 | 5348 | 1.3 points fewer misses than streams default in 5 of 5 seeds, 44% more background work |
| same, plus critical on the highest-priority stream | 4.9 | 5283 | no better than the bound alone |
| contexts, MPS, every worker limited to 50% of the SMs | 63.7 | 3295 | 57 points worse than MPS unlimited: the critical worker is throttled too |
| contexts, MPS, every worker limited to 25% | 79.7 | 2191 | 74 points worse |
| contexts, MPS, only the background worker limited to 50% (`mps_shares`) | 2.3 | 3195 | 1.4 points fewer misses than MPS unlimited in 5 of 5 seeds, 14% less background work |
| contexts, MPS, only the background worker limited to 25% | 0.8 | 2101 | 3.4 points fewer misses in 5 of 5 seeds, 44% less background work |

Reading: bounding the background batch is the cheapest lever found; it improves both numbers in streams mode (the closed-loop background keeps both slots fed with small batches). A uniform MPS limit
throttles the critical stream and is harmful; the limit has to sit on the background process only, which needed a new config setting (`mps_shares`, contexts mode, per model). A per-process limit trades
misses for background work the way a cap does, but worse: the strict gate (cap 16) gets 0.0% misses with 4648 samples per second, against 0.8% and 2101 for the 25% limit. The batch bound was tested
with an ungated background only; it was not combined with the gate.

## Limits

One scenario separates policies, with five held-out seeds and one critical model; a heavier or burstier mix could rank differently. The critical-only floor was measured on streams mode only.
MPS client limit was the daemon default except in the share-limit runs above. The interference policy is not run on two
cards: it took one cost model and the service required one card fingerprint, although a profile per card had been recorded
on the host (P6.6 gap, since fixed in code, see `implementation_plan.md`). Placement comparison (E5 in `p6_host_plan.md`) was not run: every placement fits in 24 GB and the busy
phase needs both cards, so replication is the only placement that serves it; the planner is unit-tested only. The adaptive controller was not tuned for these cards. Nsight Compute did not run on this driver.
