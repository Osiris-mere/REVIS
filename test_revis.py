import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from experiment import check_split, metrics
from revis import Gate, MADRSteeringHook_visual_only, Qwen, component, directions


class Tests(unittest.TestCase):
    def test_projection(self):
        x = torch.tensor([[1.0, 3.0], [2.0, 4.0], [3.0, 6.0]])
        v = directions(x, torch.tensor([[1.0, 0.0], [2.0, 0.0], [4.0, 0.0]]))
        self.assertAlmostEqual(float(v["visual"][0]), 0)
        self.assertAlmostEqual(float(v["visual"].norm()), 13 / 3, places=5)

    def test_constant(self):
        self.assertEqual(component(torch.ones(3, 2)).norm(), 0)

    def test_short(self):
        with self.assertRaises(ValueError):
            component(torch.ones(1, 2))

    def test_parity(self):
        torch.manual_seed(42)
        v = torch.randn(128)
        h = torch.randn(2, 32, 128)
        ref = MADRSteeringHook_visual_only({"visual": v}, 0, 2.5, 0.02, 1.0)
        torch.testing.assert_close(
            Gate(v, 0, 0.02, "fixed").hook_fn(None, None, h), ref.hook_fn(None, None, h)
        )

    def test_adaptive(self):
        h = torch.tensor([[[0.0, 1.0], [-1.0, 10.0], [-1.0, 0.0]]], dtype=torch.float16)
        y, cache = Gate(torch.tensor([1.0, 0.0]), 0, 0, "adaptive").hook_fn(
            None, None, (h, 42)
        )
        self.assertEqual(cache, 42)
        self.assertEqual(y.dtype, h.dtype)
        delta = (y - h)[0, :, 0]
        self.assertEqual(delta[0], 0)
        self.assertGreater(delta[2], delta[1])

    def test_cleanup(self):
        m = Qwen.__new__(Qwen)
        m.layers = [torch.nn.Identity()]
        m.model = Mock()
        m.encode = Mock(side_effect=RuntimeError)
        with self.assertRaises(RuntimeError):
            m.predict(Path("x"), "q", Gate(torch.ones(2), 0, 0, "fixed"))
        self.assertFalse(m.layers[0]._forward_hooks)

    def test_metrics(self):
        m = metrics(
            [
                {"label": x, "prediction": y}
                for x in ("yes", "no")
                for y in ("yes", "no")
            ]
        )
        for k in ("accuracy", "precision", "recall", "f1", "yes_ratio"):
            self.assertEqual(m[k], 0.5)

    def test_no_positive(self):
        self.assertEqual(metrics([{"label": "no", "prediction": "no"}])["f1"], 0)

    def test_bad_label(self):
        with self.assertRaises(ValueError):
            metrics([{"label": "yes", "prediction": "?"}])

    def test_leak(self):
        with self.assertRaises(ValueError):
            check_split({"x"}, [{"image": "x"}])
