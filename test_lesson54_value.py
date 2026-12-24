"""第54课。检验训练目标、信息隔离、候选预算和四条件排序。"""
import os
import unittest

import torch

import lesson54_value as value
from lesson54_world import robust, variants


def examples(n, seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 7, 10, generator=rng)
    win = torch.stack([x[..., 0] > 0, x[..., 0] < 0, x[..., 1] > 0, x[..., 2] > 0], 1)
    win[:, 2] = win[:, 2, :1].clone()
    return dict(x=x, strict=win, hit=win.flip(-1))


class Conditional(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.train = examples(64, 1)
        cls.cal = examples(32, 2)
        cls.model = value.fit(cls.train, cls.cal, gpu=False)

    def test_target_axes(self):
        y = value.targets(self.train)
        self.assertEqual(y.shape, (64, 7, 5, 2))
        torch.testing.assert_close(y[:, :, :4, 0], self.train["strict"].transpose(1, 2).float())
        torch.testing.assert_close(y[:, :, :4, 1], self.train["hit"].transpose(1, 2).float())
        torch.testing.assert_close(y[:, :, 4], .5*y[:, :, 0]+y[:, :, 1:4].sum(2)/6)

    def test_reverse_and_fail(self):
        test = examples(48, 3)
        result = value.predict(self.model, test["x"])
        v = result["values"]
        for i in [0, 1, 3]:
            self.assertGreater(float(((v[:, :, i] > .5) == test["strict"][:, i]).float().mean()), .80)
        self.assertTrue(torch.equal(v[:, :, 2], v[:, :1, 2].expand(-1, 7)))
        self.assertTrue(((v >= 0) & (v <= 1)).all())
        # 相同的观测，即使交换两个条件的所有训练标签，另外两列结果也应保持不变。
        def swap(data):
            return dict(x=data["x"], **{k: data[k][:, [1, 0, 2, 3]] for k in ("strict", "hit")})
        exchanged = value.fit(swap(self.train), swap(self.cal), gpu=False)
        changed = value.predict(exchanged, test["x"])["values"]
        torch.testing.assert_close(changed, v[..., [1, 0, 2, 3]])

    def test_mixture_and_risk(self):
        x = torch.tensor([[1., .1, .2, .5], [.65, .6, .2, .5]])
        self.assertEqual(int(value.average(x).argmax()), 0)
        self.assertEqual(int(robust(x).argmax()), 1)
        self.assertAlmostEqual(float(robust(x)[1]), .35*.65+.4*.6+.1*.5+.15*.6, places=6)

    def test_proposals_and_pools(self):
        candidates = torch.zeros(4, 7, 3)
        candidates[..., 0] = 1.4
        candidates[:, :, 2] = torch.tensor([0., 5., 10., 16.])[:, None]
        a = variants(candidates)
        self.assertEqual(a.shape, (4, 12, 3))
        self.assertTrue((a[..., :2].norm(dim=-1) <= 1.40001).all())
        t = a[..., 2]
        self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())
        self.assertEqual([len(p) for p in value.POOLS], [7]*5+[8]*3)
        self.assertEqual(value.POOLS[5][-1], 7)
        self.assertEqual(value.POOLS[6][-1], 8)

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_gpu_fit(self):
        gpu = value.fit(self.train, self.cal)
        self.assertIn("OpenCL", gpu["device"])
        x = examples(12, 7)["x"]
        for k, z in value.predict(self.model, x).items():
            torch.testing.assert_close(z, value.predict(gpu, x)[k], atol=3e-4, rtol=3e-4)


if __name__ == "__main__":
    unittest.main()
