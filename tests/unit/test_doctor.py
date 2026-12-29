import unittest

from adaptive_inference_serving.doctor import SUPPORTED, UNKNOWN, UNSUPPORTED, probe_feature


class ProbeFeatureTest(unittest.TestCase):
    def test_true_and_none_are_supported(self):
        self.assertEqual(probe_feature("a", "m", lambda: True)["status"], SUPPORTED)
        self.assertEqual(probe_feature("a", "m", lambda: None)["status"], SUPPORTED)

    def test_false_is_unsupported(self):
        self.assertEqual(probe_feature("a", "m", lambda: False)["status"], UNSUPPORTED)

    def test_exception_is_unknown_with_error(self):
        def boom():
            raise RuntimeError("no device")

        r = probe_feature("a", "m", boom)
        self.assertEqual(r["status"], UNKNOWN)
        self.assertIn("no device", r["error"])


if __name__ == "__main__":
    unittest.main()
