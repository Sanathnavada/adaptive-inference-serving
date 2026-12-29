# P5.0 scenario calibration: the critical-only floor against load and deadline (GTX 1650, WSL2)

Question: at which arrival rate and deadline does the critical stream alone, with no background work, miss under 1% of
its deadlines, so that a miss ratio above the 5% target in P5 means real interference? Method: the MobileNetV3
critical stream (16-sample requests, solo service about 19 ms, so about 51 requests per second one at a time) alone,
Poisson at four rates and gamma-gap bursty traffic (coefficient of variation 2) at two, 3 seeds each (14000 to 14002),
25 s window after 5 s warmup, streams mode, plus two rates in contexts mode (`configs/suites/p5_floor_*.toml`). The
deadline does not change what the gate does with a single class, so the floor at every deadline comes from the recorded
latencies (offered time to result time): `scripts/reports/p5_floor_report.py`. Raw runs: `~/archives/gpulab/p5_floor_2026-12-26`.

Floor, miss percent at a deadline (pooled over seeds):

| Traffic | Busy | 50 ms | 80 ms | 100 ms | 120 ms | 150 ms | Smallest deadline under 1% |
|---|---|---|---|---|---|---|---|
| streams, 15/s | 30% | 4.7 | 0.6 | 0.1 | 0.0 | 0.0 | 80 ms |
| streams, 30/s | 60% | 15.2 | 3.5 | 1.1 | 0.1 | 0.0 | 120 ms |
| streams, 40/s (2 of 3 runs) | 80% | 43.2 | 20.8 | 11.8 | 6.2 | 2.4 | none up to 150 ms |
| streams, 46/s | 90% | 69.0 | 49.7 | 40.2 | 31.4 | 20.7 | none |
| streams, bursty 15/s | 30% | 40.9 | 19.7 | 12.0 | 6.5 | 2.3 | none |
| streams, bursty 30/s | 60% | 54.6 | 33.9 | 24.6 | 17.9 | 11.8 | none |
| contexts, 15/s | 30% | 4.4 | 0.3 | 0.0 | 0.0 | 0.0 | 80 ms |
| contexts, 30/s | 60% | 18.8 | 6.7 | 4.0 | 3.5 | 3.0 | none |

Findings:
1. **The P4 setting sits on a floor of about 4 to 5%.** At 15 per second the critical stream alone misses 4.7% of a 50 ms
   deadline, which matches the P4 floors (3.6% streams, 4.6% contexts) and is just under the 5% target. Misses at this
   load are critical requests waiting behind the previous critical batch: the deadline is only 2.6 times the solo service.
2. **The floor rises steeply with load and with burstiness.** At 60% busy the floor at 50 ms is 15%; at 80% the stream
   alone does not reach 1% at any deadline up to 150 ms; at 90% it is overloaded. Bursty traffic at the same mean rate
   (gaps with coefficient of variation 2) multiplies the floor by roughly eight at 50 ms and still misses 2.3% at 150 ms at
   the light rate. A burstiness sweep therefore needs a lower mean rate or a longer deadline.
3. **Contexts is worse at the tail at 60% busy** (3.0% at 150 ms against 0.0% in streams, p99 latency about four times
   higher), driven by one of three runs (7.1% worst single run); with 3 seeds this is a flag, not a finding.
4. **The P4 conclusion is tied to the tight deadline.** At 50 ms and 30% busy the floor is already 4 to 5%, so good policies
   are compressed against it and a small background cap looked best. With an 80 ms deadline the floor is under 1%, and a
   larger cap may meet the target; which static cap is best there is for the P5.3 calibration to decide, not assumed.
5. **One run was rejected** (40/s seed 14001, generator lag p99 165 ms, an overloaded stream); the 40/s row has 2 runs.

Decisions for the P5 scenarios (deadlines where the critical-only floor is under 1%, rates at 30% and 60% busy):
- steady light load: 15 per second, deadline 80 ms (floor 0.6% streams, 0.3% contexts);
- phased load, quiet 15 per second, high 30 per second, quiet 15 per second: deadline 120 ms in streams (floor 0.1% in both
  phases). In contexts the 30 per second phase has a floor of 3.5%, so contexts uses a lower high rate, measured with
  the same script, or reports that floor as the limit;
- burstiness sweep: gamma gaps at coefficient of variation 1, 2 and 3 run at a lower mean rate than 15 per second, chosen with
  the same script so the Poisson case is under 1%;
- the 50 ms, 15 per second scenario stays as the labelled historical case with its 4 to 5% floor reported as the limit.

Limits: 3 seeds per cell (pooled over about 1100 to 3400 requests), streams mostly, one device, smooth and Gamma arrivals
only. The tails below 1% are estimated from a few hundred to a few thousand requests per cell, so a 1% floor is
approximate. On another device the sweep is rerun, not reused:

```bash
.venv/bin/adaptive-inference-serving matrix --suite configs/suites/p5_floor_streams.toml --out <out>/p5_floor_streams
.venv/bin/python scripts/reports/p5_floor_report.py <out>
```
