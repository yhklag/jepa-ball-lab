"""实测结果、成对偏好、概率标定与旧指令保护的独立复核。"""
import json
import os
import unittest

import torch

from lesson53_value import _guard, _pairs, calibration, fit, predict


def example(seed):
    x = torch.randn(128, 7, 6, generator=torch.Generator().manual_seed(seed))
    strict = torch.stack([x[..., 0] > -.25, x[..., 0] > .5], 1)
    hit = torch.stack([x[..., 1] > 0, x[..., 1] > .25], 1)
    return dict(x=x, strict=strict, hit=hit)


class ValueTests(unittest.TestCase):
    def test_learned_preference_and_freeze(self):
        train, cal, test = map(example, (501, 502, 503))
        model = json.loads(json.dumps(fit(train, cal, gpu=False), allow_nan=False))
        pred = predict(model, test["x"])
        self.assertLessEqual(model["after"]["brier"], model["before"]["brier"]+1e-7)
        self.assertGreater(model["pairs"], 0)
        for k in ("value", "rank"):
            choice = pred[k].argmax(1)
            self.assertGreater(float(test["strict"][torch.arange(len(choice)), :, choice].float().mean()), .83)
        torch.testing.assert_close(pred["safe"][:, 1:], pred["rank"][:, 1:])
        torch.testing.assert_close(pred["safe"][:, 0], pred["rank"][:, 0]+model["margin"])
        for k, v in predict(model, test["x"][:1]).items():
            torch.testing.assert_close(v, pred[k][:1])
        # 只翻转训练集的真实结果，成对预测的正负也必须互换。
        inverted = fit(dict(train, strict=~train["strict"]), cal, gpu=False)
        torch.testing.assert_close(predict(inverted, test["x"])["rank"], -pred["rank"],
                                   rtol=1e-4, atol=1e-4)

    def test_no_cross_world_or_cross_fault_pairs(self):
        phi = torch.arange(14).view(2, 7, 1)
        ok = torch.zeros(2, 2, 7, dtype=torch.bool)
        ok[0, 0] = True
        self.assertEqual(len(_pairs(phi, ok)), 0)
        ok[1, 1, -1] = True
        self.assertEqual(sorted(_pairs(phi, ok).flatten().tolist()), list(range(1, 7)))
        d = example(5)
        d["strict"].fill_(False)
        model = fit(d, example(6), gpu=False)
        self.assertEqual(model["pairs"], 0)
        self.assertEqual(float(predict(model, d["x"])["rank"].abs().sum()), 0.)

    def test_protect_only_old_wins(self):
        d = example(9)
        d["strict"].fill_(False)
        d["strict"][:20, 0, 0] = True
        d["strict"][20:, :, 1] = True
        rank = torch.zeros(len(d["x"]), 7)
        rank[:, 1] = .3
        rank[:19, 1] = .01
        margin, grid = _guard(rank, d)
        winner = next(row for row in grid if row["margin"] == margin)
        self.assertEqual(winner["lost"], 1)
        self.assertEqual(winner["changed"], 109)
        self.assertTrue(winner["eligible"])

    def test_calibration_counts_each_execution(self):
        p = torch.tensor([[.0, .25, 1.]])
        labels = torch.tensor([[[0, 1, 1], [0, 0, 1]]])
        metrics = calibration(p, labels)
        self.assertEqual(metrics["n"], 6)
        self.assertAlmostEqual(metrics["brier"], (.75**2+.25**2)/6)
        self.assertAlmostEqual(metrics["ece"], .25/3)
        self.assertEqual(metrics["bins"][2], dict(n=2, p=.25, rate=.5))
        self.assertEqual(metrics["bins"][9]["n"], 2)
        with self.assertRaises(ValueError):
            calibration(p+1., labels)

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 价值训练复核")
    def test_gpu_matches_cpu(self):
        train, cal = example(12), example(14)
        cpu, gpu = fit(train, cal, gpu=False), fit(train, cal)
        self.assertIn("OpenCL", gpu["device"])
        x = example(15)["x"]
        a, b = predict(cpu, x), predict(gpu, x)
        for k in a:
            torch.testing.assert_close(a[k], b[k], rtol=1e-3, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
