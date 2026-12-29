import unittest

from adaptive_inference_serving.runtime.stages import plan_stages


class PlanStagesTest(unittest.TestCase):
    def test_groups_cover_every_unit_once_in_order(self):
        ranges = plan_stages([3, 1, 4, 1, 5, 9, 2, 6], 3)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], 8)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])))
        self.assertEqual(len(ranges), 3)

    def test_the_longest_group_is_as_short_as_possible(self):
        import itertools
        import random

        rng = random.Random(7)
        for _ in range(40):
            times = [rng.randint(1, 20) for _ in range(rng.randint(2, 9))]
            stages = rng.randint(1, 5)
            ranges = plan_stages(times, stages)
            got = max(sum(times[a:b]) for a, b in ranges)
            best = min(
                max(sum(times[a:b]) for a, b in zip((0, *cuts), (*cuts, len(times))))
                for k in range(0, min(stages, len(times)))
                for cuts in itertools.combinations(range(1, len(times)), k))
            self.assertEqual(got, best, (times, stages, ranges))

    def test_fewer_units_than_stages_gives_one_group_per_unit(self):
        self.assertEqual(plan_stages([2.0, 2.0], 5), [(0, 1), (1, 2)])

    def test_a_single_stage_is_the_whole_model(self):
        self.assertEqual(plan_stages([1.0, 2.0, 3.0], 1), [(0, 3)])

    def test_equal_units_split_evenly(self):
        self.assertEqual(plan_stages([1.0] * 6, 3), [(0, 2), (2, 4), (4, 6)])

    def test_rejects_bad_input(self):
        for bad in ([], [1.0, 0.0], [1.0, -1.0]):
            with self.assertRaises(ValueError):
                plan_stages(bad, 2)
        with self.assertRaises(ValueError):
            plan_stages([1.0], 0)


if __name__ == "__main__":
    unittest.main()
