import gc
import unittest

from adaptive_inference_serving.serving.gc_guard import NO_FULL_COLLECTION, GcGuard


class GcGuardTest(unittest.TestCase):
    def setUp(self):
        self._threshold = gc.get_threshold()
        self.addCleanup(lambda: (gc.set_threshold(*self._threshold), gc.unfreeze()))

    def test_start_freezes_and_stop_restores_everything(self):
        keep = [object() for _ in range(10)]
        g = GcGuard(full_collection_threshold=NO_FULL_COLLECTION)
        g.start()
        self.assertGreater(gc.get_freeze_count(), 0)
        self.assertEqual(gc.get_threshold()[2], NO_FULL_COLLECTION)
        self.assertTrue(g.stats()["gc_full_collections_deferred"])
        g.stop()
        self.assertEqual(gc.get_threshold(), self._threshold)
        self.assertEqual(gc.get_freeze_count(), 0)
        self.assertEqual(len(keep), 10)
        g.stop()  # stopping twice is harmless

    def test_default_keeps_the_interpreters_full_collection_threshold(self):
        g = GcGuard()
        g.start()
        self.addCleanup(g.stop)
        self.assertEqual(gc.get_threshold(), self._threshold)
        self.assertFalse(g.stats()["gc_full_collections_deferred"])

    def test_cannot_start_twice_and_rejects_a_non_positive_sweep_gap(self):
        g = GcGuard()
        g.start()
        self.addCleanup(g.stop)
        with self.assertRaises(RuntimeError):
            g.start()
        with self.assertRaises(ValueError):
            GcGuard(idle_sweep_s=0)

    def test_idle_sweep_needs_nothing_outstanding_and_the_gap_elapsed(self):
        g = GcGuard(idle_sweep_s=10.0)
        g.start()
        self.addCleanup(g.stop)
        base = g._last_sweep_s
        self.assertFalse(g.idle_sweep(outstanding=0, now_s=base + 9.9))
        self.assertFalse(g.idle_sweep(outstanding=3, now_s=base + 50))
        self.assertTrue(g.idle_sweep(outstanding=0, now_s=base + 10.0))
        self.assertFalse(g.idle_sweep(outstanding=0, now_s=base + 15.0))
        self.assertTrue(g.idle_sweep(outstanding=0, now_s=base + 20.0))
        self.assertEqual(g.stats()["gc_idle_sweeps"], 2)

    def test_no_sweep_gap_never_sweeps(self):
        g = GcGuard()
        g.start()
        self.addCleanup(g.stop)
        self.assertFalse(g.idle_sweep(outstanding=0, now_s=g._last_sweep_s + 1e9))

    def test_a_sweep_is_counted_but_is_not_a_pause_a_request_suffers(self):
        g = GcGuard(idle_sweep_s=1.0)
        g.start()
        self.addCleanup(g.stop)
        gc.disable()  # allocation alone must not trigger collections whose pauses would be counted
        self.addCleanup(gc.enable)
        junk = []
        for _ in range(20000):
            a, b = [], []
            a.append(b)
            b.append(a)
            junk.append(a)
        del junk
        before_pause, before_full = g.max_pause_ns, g.collections[2]
        self.assertTrue(g.idle_sweep(0, g._last_sweep_s + 5))
        self.assertGreater(g.collections[2], before_full)
        self.assertEqual(g.max_pause_ns, before_pause)

    def test_a_collection_outside_a_sweep_sets_the_longest_pause(self):
        g = GcGuard()
        g.start()
        self.addCleanup(g.stop)
        gc.collect()
        self.assertGreater(g.max_pause_ns, 0)
        self.assertGreater(g.collections[2], 0)


if __name__ == "__main__":
    unittest.main()
