"""第52课。生成器只看前缀，权重改变能改变预测，且 GPU 拟合可在 CPU 复核。"""
import json
import os
import unittest

import torch

from lesson52_net import axes, fit, generate, teachers


def example():
    # 相同扇区有两个动作，只有结合观测才能知道哪一个更好。
    x = torch.rand(240, 9, generator=torch.Generator().manual_seed(52))
    x[:, :2] = torch.tensor([1., 0.])
    x[:, 3] = (x[:, 3] > .5).float()
    a = axes(x)
    low = torch.cat([.45*a, torch.full_like(a[..., :1], 2)], -1)
    high = torch.cat([1.25*a, torch.full_like(a[..., :1], 14)], -1)
    prefer = x[:, 3:4].expand(-1, 6)
    return x, torch.cat([low, high], 1), torch.cat([1-prefer, prefer], 1)


class GeneratorTests(unittest.TestCase):
    def test_return_changes_command(self):
        x, y, w = example()
        model = fit(x[:200], y[:200], w[:200], gpu=False)
        frozen = json.loads(json.dumps(model, allow_nan=False))
        actions = generate(frozen, x[200:])
        self.assertEqual(actions.shape, (40, 6, 3))
        expected = teachers(x[200:], y[200:], w[200:])[2]
        self.assertLess((actions-expected).abs().mean(), .4)
        other = fit(x[:200], y[:200], 1-w[:200], gpu=False)
        self.assertGreater((actions-generate(other, x[200:])).abs().mean(), 2)
        torch.testing.assert_close(actions[:1], generate(frozen, x[200:201]))

    def test_budget_and_missing_modes(self):
        x, y, w = example()
        model = fit(x, y[:, :1], w[:, :1], gpu=False)
        self.assertEqual(model["counts"][1:], [0]*5)
        actions = generate(model, x*100)
        self.assertTrue(actions.isfinite().all())
        self.assertLessEqual(actions[..., :2].norm(dim=-1).max(), 1.40001)
        delay = actions[..., 2]
        self.assertTrue(((delay >= 0) & (delay <= 16) & (delay == delay.round())).all())
        with self.assertRaises(ValueError):
            fit(x, y, -w, gpu=False)

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 训练复核")
    def test_training_on_gpu(self):
        x, y, w = example()
        cpu, gpu = fit(x, y, w, gpu=False), fit(x, y, w)
        self.assertIn("OpenCL", gpu["device"])
        torch.testing.assert_close(torch.tensor(cpu["readout"]), torch.tensor(gpu["readout"]),
                                   rtol=1.e-3, atol=1.e-4)
        torch.testing.assert_close(generate(cpu, x), generate(gpu, x), rtol=1.e-3, atol=1.e-4)


if __name__ == "__main__":
    unittest.main()
