import dataclasses
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.bench.producer import ArrivalProducer
from adaptive_inference_serving.bench.trace import NS, generate_trace, read_trace, trace_hash, write_trace
from adaptive_inference_serving.clocks import RealClock
from adaptive_inference_serving.config import ScenarioConfig, TrafficConfig


def scenario(**over):
    t = TrafficConfig("resnet50", "critical", "poisson", 20.0, 1, 50.0)
    return ScenarioConfig("t", 10.0, [t], **over)


class TraceTest(unittest.TestCase):
    def test_deterministic_and_seed_sensitive(self):
        a, b = generate_trace(scenario(), 7), generate_trace(scenario(), 7)
        self.assertEqual(a, b)
        self.assertEqual(trace_hash(a), trace_hash(b))
        self.assertNotEqual(trace_hash(a), trace_hash(generate_trace(scenario(), 8)))

    def test_sorted_unique_ids_and_in_window(self):
        tr = generate_trace(scenario(), 1)
        self.assertEqual([a.offset_ns for a in tr], sorted(a.offset_ns for a in tr))
        self.assertEqual(len({a.request_id for a in tr}), len(tr))
        self.assertTrue(all(0 <= a.offset_ns < 10 * NS for a in tr))
        self.assertTrue(150 < len(tr) < 250)  # ~200 expected

    def test_periodic_has_no_drift(self):
        sc = scenario()
        sc = dataclasses.replace(sc, traffic=[dataclasses.replace(sc.traffic[0], distribution="periodic", rate_per_s=8.0)])
        tr = generate_trace(sc, 0)
        self.assertEqual(len(tr), 80)
        self.assertEqual(tr[79].offset_ns, round(79 / 8 * NS))

    def test_gamma_keeps_the_mean_rate_and_sets_the_spread(self):
        import statistics
        base = scenario()
        for cv in (0.5, 1.0, 2.0, 3.0):
            sc = dataclasses.replace(base, duration_s=2000.0,
                                     traffic=[dataclasses.replace(base.traffic[0], distribution="gamma", rate_per_s=20.0, cv=cv)])
            offsets = [a.offset_ns for a in generate_trace(sc, 4)]
            gaps = [(b - a) / NS for a, b in zip(offsets, offsets[1:])]
            self.assertAlmostEqual(len(offsets) / 2000.0, 20.0, delta=1.0, msg=f"cv {cv}")
            self.assertAlmostEqual(statistics.pstdev(gaps) / statistics.mean(gaps), cv, delta=0.15 * cv, msg=f"cv {cv}")
        a = generate_trace(dataclasses.replace(base, traffic=[dataclasses.replace(base.traffic[0], distribution="gamma", cv=2.0)]), 9)
        b = generate_trace(dataclasses.replace(base, traffic=[dataclasses.replace(base.traffic[0], distribution="gamma", cv=2.0)]), 9)
        self.assertEqual(a, b)

    def test_phase_boundaries_and_stream_independence(self):
        base = scenario()
        phased = dataclasses.replace(base.traffic[0], phase_start_s=2.0, phase_end_s=4.0)
        tr = generate_trace(dataclasses.replace(base, traffic=[phased]), 3)
        self.assertTrue(all(2 * NS <= a.offset_ns < 4 * NS for a in tr))
        # Adding a second stream must not change the first stream's arrivals.
        other = TrafficConfig("mobilenet_v3_large", "background", "poisson", 5.0)
        both = generate_trace(dataclasses.replace(base, traffic=[base.traffic[0], other]), 5)
        solo = generate_trace(base, 5)
        self.assertEqual([a.offset_ns for a in both if a.phase == 0], [a.offset_ns for a in solo])

    def test_file_round_trip(self):
        tr = generate_trace(scenario(), 2)
        with tempfile.TemporaryDirectory() as d:
            h = write_trace(tr, Path(d) / "w.jsonl")
            self.assertEqual(read_trace(Path(d) / "w.jsonl"), tr)
            self.assertEqual(h, trace_hash(tr))


class ProducerTest(unittest.TestCase):
    def test_delivers_all_on_schedule_and_never_blocks_on_slow_sink(self):
        sc = scenario()
        sc = dataclasses.replace(sc, duration_s=0.3, traffic=[dataclasses.replace(sc.traffic[0], rate_per_s=100.0)])
        tr = generate_trace(sc, 4)
        got = []
        p = ArrivalProducer(tr, lambda a, due, now: got.append(a.request_id) or True)
        p.start(RealClock().now_ns() + 20_000_000)
        p.join(5)
        self.assertEqual(got, [a.request_id for a in tr])
        self.assertEqual(len(p.lags_ns), len(tr))
        self.assertTrue(all(lag >= 0 for lag in p.lags_ns))
        self.assertLess(p.lag_quantile_ns(0.99), 20_000_000)

    def test_overflow_is_recorded_not_hidden(self):
        sc = scenario()
        sc = dataclasses.replace(sc, duration_s=0.1, traffic=[dataclasses.replace(sc.traffic[0], rate_per_s=200.0)])
        tr = generate_trace(sc, 4)
        p = ArrivalProducer(tr, lambda a, due, now: False)
        p.start(RealClock().now_ns())
        p.join(5)
        self.assertEqual(p.overflow_ids, [a.request_id for a in tr])


if __name__ == "__main__":
    unittest.main()
