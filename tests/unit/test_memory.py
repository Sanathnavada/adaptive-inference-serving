import unittest

from adaptive_inference_serving.runtime.memory import ModelFootprint, check_residency, reserve_bytes

MIB = 1 << 20
FP = [ModelFootprint("a", 100 * MIB, 200 * MIB, 5 * MIB), ModelFootprint("b", 20 * MIB, 50 * MIB, 5 * MIB),
      ModelFootprint("c", 40 * MIB, 30 * MIB, 1 * MIB)]


class MemoryPlanTest(unittest.TestCase):
    def test_reserve_uses_larger_of_fraction_and_minimum(self):
        self.assertEqual(reserve_bytes(4096 * MIB, 0.15, 256 * MIB), int(4096 * MIB * 0.15))
        self.assertEqual(reserve_bytes(1000 * MIB, 0.15, 256 * MIB), 256 * MIB)

    def test_requirement_adds_up_and_uses_only_slots_many_peaks(self):
        r = check_residency(FP, slots=2, total_bytes=4096 * MIB, context_bytes=300 * MIB,
                            reserve_fraction=0.0, reserve_min_bytes=0)
        # context 300 + weights 160 + staging 2*11 + peaks (200 + 50) = 732
        self.assertEqual(r.required_bytes, 732 * MIB)
        self.assertTrue(r.ok)

    def test_more_slots_need_more_memory(self):
        a = check_residency(FP, 1, 4096 * MIB, 0, 0.0, 0).required_bytes
        b = check_residency(FP, 2, 4096 * MIB, 0, 0.0, 0).required_bytes
        self.assertGreater(b, a)

    def test_infeasible_reports_why(self):
        r = check_residency(FP, 2, 600 * MIB, 300 * MIB, 0.15, 256 * MIB)
        self.assertFalse(r.ok)
        self.assertIn("reserve", r.reason)


if __name__ == "__main__":
    unittest.main()
