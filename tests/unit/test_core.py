import dataclasses
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.clocks import FakeClock
from adaptive_inference_serving.config import (ConfigError, RunConfig, ScenarioConfig, build, fingerprint, load_run_config, load_scenario,
                           load_suite, validate_run_config, validate_scenario)
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.types import InputSpec

ROOT = Path(__file__).resolve().parents[2]
RUN_MIN = {"schema_version": 1, "execution_kind": "cpu_fake", "mode": "serial", "model_registry": "m.toml",
           "devices": [{"visible_index": 0, "models": ["a"]}], "worker_slots": 1}


class ClockTest(unittest.TestCase):
    def test_fake_clock_only_moves_forward(self):
        c = FakeClock(5)
        c.advance_to(9)
        self.assertEqual(c.now_ns(), 9)
        with self.assertRaises(ValueError):
            c.advance_to(8)


class ConfigTest(unittest.TestCase):
    def test_repo_configs_load(self):
        for name in ("local", "fake"):
            load_run_config(ROOT / "configs" / f"{name}.toml")
        load_scenario(ROOT / "configs/scenarios/historical_15.toml")

    def test_unknown_key_and_bad_type_name_their_location(self):
        with self.assertRaisesRegex(ConfigError, r"config: unknown keys \['bogus'\]"):
            build(RunConfig, {**RUN_MIN, "bogus": 1})
        with self.assertRaisesRegex(ConfigError, r"config\.worker_slots: expected an integer"):
            build(RunConfig, {**RUN_MIN, "worker_slots": "2"})
        with self.assertRaisesRegex(ConfigError, r"missing required key 'mode'"):
            build(RunConfig, {k: v for k, v in RUN_MIN.items() if k != "mode"})
        with self.assertRaisesRegex(ConfigError, r"config\.mode"):
            build(RunConfig, {**RUN_MIN, "mode": "warp"})

    def test_contexts_and_serial_modes_require_one_slot_per_worker(self):
        for mode in ("serial", "contexts"):
            with self.assertRaisesRegex(ConfigError, rf"worker_slots must be 1 in {mode} mode"):
                validate_run_config(build(RunConfig, {**RUN_MIN, "mode": mode, "worker_slots": 2}))
        validate_run_config(build(RunConfig, {**RUN_MIN, "mode": "contexts"}))

    def test_stream_priority_only_applies_to_streams_mode_and_must_not_be_positive(self):
        sp = {"critical": -1, "background": 0}
        with self.assertRaisesRegex(ConfigError, r"stream_priority only applies to mode"):
            validate_run_config(build(RunConfig, {**RUN_MIN, "mode": "contexts", "stream_priority": sp}))
        with self.assertRaisesRegex(ConfigError, r"must be <= 0"):
            validate_run_config(build(RunConfig, {**RUN_MIN, "mode": "streams", "worker_slots": 2,
                                                  "stream_priority": {"critical": 1}}))
        cfg = build(RunConfig, {**RUN_MIN, "mode": "streams", "worker_slots": 2, "stream_priority": sp})
        validate_run_config(cfg)
        self.assertEqual(cfg.stream_priority.critical, -1)

    def test_gc_idle_sweep_gap_must_not_be_negative(self):
        with self.assertRaisesRegex(ConfigError, r"gc_idle_sweep_s must be >= 0"):
            validate_run_config(build(RunConfig, {**RUN_MIN, "server": {"gc_idle_sweep_s": -1.0}}))
        validate_run_config(build(RunConfig, {**RUN_MIN, "server": {"gc_idle_sweep_s": 0.0}}))

    def test_mps_shares_need_contexts_mode_a_resident_model_and_a_valid_percentage(self):
        share = {"model_id": "a", "thread_percentage": 25}
        with self.assertRaisesRegex(ConfigError, r"mps_shares only applies to mode"):
            validate_run_config(build(RunConfig, {**RUN_MIN, "mode": "streams", "worker_slots": 2, "mps_shares": [share]}))
        with self.assertRaisesRegex(ConfigError, r"not resident on any device"):
            validate_run_config(build(RunConfig, {**RUN_MIN, "mode": "contexts", "mps_shares": [{**share, "model_id": "zzz"}]}))
        for bad in (0, 101):
            with self.assertRaisesRegex(ConfigError, r"within 1 and 100"):
                validate_run_config(build(RunConfig, {**RUN_MIN, "mode": "contexts", "mps_shares": [{**share, "thread_percentage": bad}]}))
        with self.assertRaisesRegex(ConfigError, r"may appear once"):
            validate_run_config(build(RunConfig, {**RUN_MIN, "mode": "contexts", "mps_shares": [share, share]}))
        cfg = build(RunConfig, {**RUN_MIN, "mode": "contexts", "mps_shares": [share]})
        validate_run_config(cfg)
        self.assertEqual(cfg.mps_shares[0].thread_percentage, 25)

    def test_worker_applies_its_mps_share_before_cuda_starts(self):
        import os
        from unittest import mock

        from adaptive_inference_serving.runtime.worker import WorkerProcessSpec, apply_mps_share
        spec = WorkerProcessSpec(0, [], {}, (0,), mps_thread_percentage=30)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
            apply_mps_share(dataclasses.replace(spec, mps_thread_percentage=None))
            self.assertNotIn("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", os.environ)
            apply_mps_share(spec)
            self.assertEqual(os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"], "30")

    def test_bool_is_not_an_int(self):
        with self.assertRaises(ConfigError):
            build(RunConfig, {**RUN_MIN, "worker_slots": True})

    def test_fingerprint_is_stable_and_sensitive(self):
        a = build(RunConfig, RUN_MIN)
        self.assertEqual(fingerprint(a), fingerprint(build(RunConfig, dict(reversed(list(RUN_MIN.items()))))))
        self.assertNotEqual(fingerprint(a), fingerprint(dataclasses.replace(a, max_outstanding=1)))

    def test_scenario_rules(self):
        base = load_scenario(ROOT / "configs/scenarios/historical_15.toml")
        bad_closed = dataclasses.replace(base, traffic=[dataclasses.replace(base.traffic[0], closed_loop=True)])
        no_deadline = dataclasses.replace(base, traffic=[dataclasses.replace(base.traffic[0], deadline_ms=None)])
        bad_window = dataclasses.replace(base, warmup_s=base.duration_s)
        for sc in (bad_closed, no_deadline, bad_window):
            with self.assertRaises(ConfigError):
                validate_scenario(sc)


class SuiteTest(unittest.TestCase):
    SUITE = """name = "s"
config = "c.toml"
scenarios = ["x.toml"]
[[policies]]
name = "interference"
{fields}
"""

    def load(self, fields: str):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.toml"
            path.write_text(self.SUITE.format(fields=fields))
            return load_suite(path)

    def test_interference_policy_needs_a_profile_and_the_critical_workload(self):
        full = 'profile_path = "p.json"\ncritical_model_id = "m"\ncritical_samples = 16\ncritical_deadline_ms = 50.0'
        self.assertEqual(self.load(full).policies[0].critical_samples, 16)
        for missing in ("profile_path", "critical_model_id", "critical_samples", "critical_deadline_ms"):
            partial = "\n".join(line for line in full.splitlines() if not line.startswith(missing))
            with self.assertRaisesRegex(ConfigError, "interference policy needs"):
                self.load(partial)

    def test_queue_aware_fields_and_labels_are_validated(self):
        full = 'profile_path = "p.json"\ncritical_model_id = "m"\ncritical_samples = 16\ncritical_deadline_ms = 50.0'
        p = self.load(full + '\nmiss_budget = 0.1\nlabel = "b10"').policies[0]
        self.assertEqual((p.miss_budget, p.arrival_window_s, p.label), (0.1, 10.0, "b10"))
        for bad, why in (("miss_budget = 1.5", "miss_budget"), ("arrival_window_s = 0", "arrival_window_s"),
                         ('label = "a/b"', "label")):
            with self.assertRaisesRegex(ConfigError, why):
                self.load(full + "\n" + bad)

    def test_duplicate_policy_entries_need_distinct_labels(self):
        text = self.SUITE.format(fields='profile_path = "p.json"\ncritical_model_id = "m"\ncritical_samples = 16\n'
                                        'critical_deadline_ms = 50.0\nlabel = "a"')
        entry = text.split("[[policies]]")[1]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.toml"
            path.write_text(text + "[[policies]]" + entry.replace('label = "a"', 'label = "b"'))
            self.assertEqual([p.label for p in load_suite(path).policies], ["a", "b"])
            path.write_text(text + "[[policies]]" + entry)
            with self.assertRaisesRegex(ConfigError, "distinct"):
                load_suite(path)

    def test_gamma_arrivals_need_a_positive_cv_and_other_distributions_reject_one(self):
        from adaptive_inference_serving.config import TrafficConfig
        crit = TrafficConfig("m", "critical", "gamma", 10.0, 1, 50.0)
        validate_scenario(ScenarioConfig("s", 10.0, [dataclasses.replace(crit, cv=2.0)]))
        for bad, why in ((dataclasses.replace(crit, cv=0.0), "cv must be > 0"),
                         (dataclasses.replace(crit, distribution="poisson", cv=2.0), "only to the gamma")):
            with self.assertRaisesRegex(ConfigError, why):
                validate_scenario(ScenarioConfig("s", 10.0, [bad]))

    def test_suite_guards_catch_a_wrong_mode_or_background_cap(self):
        root = Path(__file__).resolve().parents[2]
        def suite(config: str, guards: str) -> str:
            return (f'name = "g"\nconfig = "{root / config}"\n{guards}scenarios = ["s.toml"]\n'
                    '[[policies]]\nname = "static_gate"\n')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.toml"
            path.write_text(suite("configs/local_resident.toml", 'expect_mode = "contexts"\n'))
            with self.assertRaisesRegex(ConfigError, "expects mode 'contexts'"):
                load_suite(path)
            path.write_text(suite("configs/local_contexts_bgcap4.toml", 'expect_background_max_samples = 2\n'))
            with self.assertRaisesRegex(ConfigError, "background batch cap of 2"):
                load_suite(path)
            path.write_text(suite("configs/local_contexts_bgcap2.toml",
                                  'expect_mode = "contexts"\nexpect_background_max_samples = 2\n'))
            self.assertEqual(load_suite(path).expect_mode, "contexts")

    def test_shipped_p4v2_suites_run_the_mode_and_cap_their_names_say(self):
        root = Path(__file__).resolve().parents[2]
        suites = sorted((root / "configs/suites").glob("p4v2_*.toml"))
        self.assertGreaterEqual(len(suites), 10)
        for path in suites:
            suite = load_suite(path)
            self.assertEqual(suite.expect_mode, "contexts" if "contexts" in path.stem else "streams", path.stem)

    def test_shipped_evaluation_suites_load(self):
        root = Path(__file__).resolve().parents[2]
        for name in ("p4_eval_streams", "p4_eval_streams_bgcap4", "p4_eval_contexts", "p4_eval_contexts_bgcap4"):
            self.assertEqual(load_suite(root / f"configs/suites/{name}.toml").seed_base, 11000)


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.reg = ModelRegistry.load(ROOT / "configs/models.toml")
        self.spec = self.reg.get_spec("resnet50")

    def fixture(self, samples, shape=None, dtype="float32"):
        return InputSpec("fixture", shape or (samples, 3, 224, 224), dtype, "image_224", 1)

    def test_valid_fixture_passes(self):
        self.reg.validate_input(self.spec, self.fixture(4), 4, 1 << 24)

    def test_rejections(self):
        cases = [(self.fixture(4), 3), (self.fixture(3), 3), (self.fixture(4, (4, 3, 100, 100)), 4),
                 (self.fixture(4, dtype="float16"), 4), (self.fixture(16, (16, 3, 224, 224)), 16)]
        for inp, n in cases:
            with self.subTest(shape=inp.shape, n=n), self.assertRaises(ValueError):
                self.reg.validate_input(self.spec, inp, n, 1 << 30)

    def test_byte_limit_and_tensor_length(self):
        with self.assertRaises(ValueError):
            self.reg.validate_input(self.spec, self.fixture(8), 8, 1000)
        t = InputSpec("tensor", (1, 3, 224, 224), "float32", data=b"\0" * 10)
        with self.assertRaises(ValueError):
            self.reg.validate_input(self.spec, t, 1, 1 << 30)

    def test_unknown_model(self):
        with self.assertRaises(KeyError):
            self.reg.get_spec("nope")


if __name__ == "__main__":
    unittest.main()
