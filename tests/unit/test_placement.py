import dataclasses
import unittest

from adaptive_inference_serving.errors import PlacementError
from adaptive_inference_serving.profile.keys import Estimate, Missing
from adaptive_inference_serving.runtime.memory import ModelFootprint
from adaptive_inference_serving.serving.placement import (DeviceCapacity, ModelForecast, PlacementLimits, PlacementPlanner)

MIB = 1 << 20
MS = 1_000_000


def est(p50_ms: float) -> Estimate:
    return Estimate("r", int(p50_ms * MS), int(p50_ms * MS * 1.2), 0, 30, 3, "high", "ok")


class Cost:
    """Solo and pair p50 in milliseconds; anything not listed is unprofiled."""

    def __init__(self, solo, pair=None):
        self._solo, self._pair = solo, pair or {}

    def solo(self, model_id, samples):
        return est(self._solo[model_id]) if model_id in self._solo else Missing("no solo cell")

    def pair(self, victim, victim_samples, partner, partner_samples):
        key = (victim, partner)
        return est(self._pair[key]) if key in self._pair else Missing("no pair cell")

    def sizes(self, model_id):
        return (8,)


def foot(model_id, mib=100):
    return ModelFootprint(model_id, mib * MIB, 0, 0)


SOLO = {"crit": 20.0, "bgA": 20.0, "bgB": 20.0}
PAIR = {("crit", "bgA"): 50.0, ("crit", "bgB"): 30.0}  # crit slows 2.5x beside bgA and 1.5x beside bgB


def planner(total_mib=250, rates=(10.0, 7.5, 7.5), copies=None, solo=None, pair=None, tol=0.02, devices=2, min_rep=1,
            totals=None):
    cost = Cost(solo or SOLO, PAIR if pair is None else pair)
    caps = [DeviceCapacity(i, (totals[i] if totals else total_mib) * MIB, 0, cost) for i in range(devices)]
    models = [ModelForecast("crit", rates[0], 8, True, foot("crit"), min_replicas=min_rep),
              ModelForecast("bgA", rates[1], 8, False, foot("bgA")),
              ModelForecast("bgB", rates[2], 8, False, foot("bgB"))]
    return PlacementPlanner(caps, models, PlacementLimits(slots=1, reserve_fraction=0.0, reserve_min_bytes=0,
                                                          max_total_copies=copies, utilization_tolerance=tol))


class FeasibilityTest(unittest.TestCase):
    def test_every_model_is_placed_and_memory_is_respected(self):
        d = planner(total_mib=250).choose()
        for _model, devs in d.chosen.placement:
            self.assertGreaterEqual(len(devs), 1)
        per_device = {}
        for model, devs in d.chosen.placement:
            for dev in devs:
                per_device[dev] = per_device.get(dev, 0) + 100
        self.assertTrue(all(v <= 250 for v in per_device.values()))

    def test_nothing_fits_is_a_typed_error_with_the_reason(self):
        with self.assertRaisesRegex(PlacementError, "no feasible placement.*needs"):
            planner(total_mib=90).choose()

    def test_the_candidates_list_every_placement_and_marks_the_infeasible_ones(self):
        d = planner(total_mib=250).choose()
        self.assertEqual(len(d.candidates), 27)  # 3 device subsets per model, 3 models
        self.assertIn("ok", {c.reason for c in d.candidates})
        self.assertTrue(any(not c.feasible and "needs" in c.reason for c in d.candidates))  # all three on one device

    def test_asymmetric_devices_put_what_only_fits_on_the_big_one_there(self):
        # device 0 holds all three, device 1 only one model
        d = planner(totals=[350, 120]).choose()
        placed = dict(d.chosen.placement)
        resident_on_1 = [m for m, devs in placed.items() if 1 in devs]
        self.assertLessEqual(len(resident_on_1), 1)

    def test_a_replica_budget_limits_total_copies(self):
        d = planner(total_mib=400, copies=3).choose()
        self.assertEqual(d.chosen.copies, 3)
        self.assertTrue(any("exceed the budget" in c.reason for c in d.candidates))

    def test_a_model_that_must_survive_a_device_loss_has_two_replicas(self):
        d = planner(total_mib=400, min_rep=2).choose()
        self.assertEqual(dict(d.chosen.placement)["crit"], (0, 1))
        with self.assertRaisesRegex(PlacementError, "min_replicas 2 exceeds the 1 devices"):
            planner(devices=1, min_rep=2)


class RankingTest(unittest.TestCase):
    def test_busy_fractions_and_interference_are_computed_from_the_profile(self):
        p = planner(total_mib=400)
        full = p.full_replication()
        # each device serves half of every model: (10 + 7.5 + 7.5) / 2 requests per second at 20 ms = 0.25
        self.assertAlmostEqual(full.max_utilization, 0.25)
        # crit beside bgA: (2.5 - 1) x 0.075 busy, beside bgB: (1.5 - 1) x 0.075 busy
        self.assertAlmostEqual(full.interference_risk, 1.5 * 0.075 + 0.5 * 0.075)
        self.assertEqual(full.unprofiled, ())

    def test_with_equal_busy_fractions_the_critical_model_is_kept_apart(self):
        # memory allows two models per device; a huge tolerance makes every busy fraction a tie so only risk decides
        d = planner(total_mib=250, tol=10.0).choose()
        placed = dict(d.chosen.placement)
        crit_devices = set(placed["crit"])
        neighbours = {m for m, devs in placed.items() if m != "crit" and crit_devices & set(devs)}
        self.assertEqual(neighbours, set())
        self.assertEqual(d.basis, "ranked")

    def test_a_clearly_lower_busy_fraction_beats_lower_interference(self):
        # one device is much slower (high solo times via a second cost model would be needed); here the load is high
        # enough that splitting into 1 + 2 models overloads a device while replication shares the load
        p = planner(total_mib=400, rates=(20.0, 15.0, 15.0), tol=0.02)
        d = p.choose()
        self.assertEqual(dict(d.chosen.placement), {m: (0, 1) for m in ("bgA", "bgB", "crit")})
        self.assertAlmostEqual(d.chosen.max_utilization, 0.5)

    def test_a_missing_pair_cell_is_assumed_conservative_and_reported(self):
        p = planner(total_mib=400, pair={})
        full = p.full_replication()
        self.assertEqual(len(full.unprofiled), 4)  # crit beside each background model on both devices
        self.assertTrue(all(u.startswith("pair:") for u in full.unprofiled))
        self.assertAlmostEqual(full.interference_risk, (3.0 - 1.0) * 0.075 * 2)

    def test_a_missing_solo_cell_falls_back_to_full_replication_and_says_so(self):
        solo = dict(SOLO)
        del solo["bgB"]
        d = planner(total_mib=400, solo=solo).choose()
        self.assertEqual(d.basis, "full_replication_unknown_profile")
        self.assertEqual(dict(d.chosen.placement), {m: (0, 1) for m in ("bgA", "bgB", "crit")})

    def test_the_choice_is_deterministic_and_independent_of_input_order(self):
        a = planner(total_mib=250).choose().chosen.placement
        self.assertEqual(a, planner(total_mib=250).choose().chosen.placement)
        p = planner(total_mib=250)
        shuffled = PlacementPlanner(list(reversed(list(p.devices.values()))), list(reversed(list(p.models.values()))), p.limits)
        self.assertEqual(a, shuffled.choose().chosen.placement)


class GuardTest(unittest.TestCase):
    def test_a_search_space_beyond_the_limit_is_refused_not_sampled(self):
        p = planner()
        small = dataclasses.replace(p.limits, max_candidates=10)
        with self.assertRaisesRegex(PlacementError, "exceed max_candidates"):
            PlacementPlanner(list(p.devices.values()), list(p.models.values()), small).choose()

    def test_duplicate_ids_and_empty_inputs_are_refused(self):
        p = planner()
        with self.assertRaises(PlacementError):
            PlacementPlanner([], list(p.models.values()), p.limits)
        with self.assertRaisesRegex(PlacementError, "unique"):
            PlacementPlanner(list(p.devices.values()) * 2, list(p.models.values()), p.limits)


if __name__ == "__main__":
    unittest.main()
