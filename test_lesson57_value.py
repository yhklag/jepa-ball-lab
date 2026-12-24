"""第57课。条件标签、校准、输入边界与后端对照。"""
import os
import unittest

import torch

import lesson57_value as value
from lesson57_world import probes


def examples(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 9, 50, generator=g)
    y = torch.rand(n, 4, 9, generator=g) > .64
    y[::4, 1, :8] = False
    y[1::4, 0, :] = False
    y[2::4, :2, 0] = True
    return dict(x=x, strict=y)


class Probability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.train = examples(96, 1)
        cls.cal = examples(48, 2)
        cls.model = value.fit(cls.train, cls.cal, gpu=False)

    def test_label_conditioning_and_first_rescue(self):
        d = examples(3, 4)
        y = d["strict"].zero_()
        y[0, :2, 0] = True
        y[1, 0, 1] = y[1, 1, 2] = True
        y[2, :2, 8] = True
        rows, first = value.targets(d)
        self.assertEqual(first.tolist(), [False, False, True])
        self.assertEqual(rows[0][1].flatten().tolist(), [1., 1., 0.])
        self.assertEqual(rows[1][1].flatten().tolist(), [1., 0.])
        self.assertEqual(rows[3][1].flatten().tolist(), [0., 0.]+[1.]*8)
        with self.assertRaises(ValueError):
            value.targets(dict(d, strict=y.zero_()))

    def test_no_extra_candidate_in_either_gate(self):
        x = self.cal["x"].clone()
        a = value.parts(self.model, x)
        x[:, 8] *= 400.
        torch.testing.assert_close(a, value.parts(self.model, x))
        p, q = a.unbind(1)
        self.assertTrue(((p*q <= p) & (p >= 0) & (q >= 0) & (p <= 1)).all())

    def test_same_calibration_rule(self):
        p = torch.tensor([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
        parts = value.factor(p)
        grid = value.thresholds(parts, torch.arange(3))
        torch.testing.assert_close(value.classify(parts, grid), torch.arange(3))
        torch.testing.assert_close(parts.prod(1), p[:, 0])

    def test_two_probe_conditions(self):
        x = self.cal["x"][:2].clone()
        x[1] = x[0]
        test = torch.tensor([[.4, 0.], [1., 25.]])
        local, cap = probes(x, test)
        torch.testing.assert_close(cap[0], cap[1])
        self.assertTrue((cap[:, 0] >= .35).all() and (cap[:, 0] < .525).all())
        self.assertTrue((cap[:, 1] >= .525).all() and (cap[:, 1] <= .70).all())
        torch.testing.assert_close(local[0], torch.tensor([[.35, 0.], [.45, 0.]]))
        torch.testing.assert_close(local[1], torch.tensor([[1., 20.], [1., 30.]]))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_amd_fit(self):
        model = value.fit(self.train, self.cal)
        self.assertIn("OpenCL", model["device"])
        x = examples(12, 3)["x"]
        for m, n in zip([value.parts(model, x), *value.compare(model, x, torch.zeros(12, dtype=torch.long))],
                        [value.parts(self.model, x), *value.compare(self.model, x, torch.zeros(12, dtype=torch.long))],
                        strict=True):
            torch.testing.assert_close(m, n, atol=3e-4, rtol=3e-4)


if __name__ == "__main__":
    unittest.main()
