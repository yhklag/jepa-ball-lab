"""第56课。概率恒等式、无解判断的输入边界、按需参选与计算后端。"""
import os
import unittest

import torch

import lesson56_value as value


def examples(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, 50, generator=g)
    y = torch.rand(n, 4, 8, generator=g) > .64
    y[::4, 1, :] = False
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

    def test_extreme_and_intermediate_cells(self):
        p = torch.tensor([1., 1., 0., 0., .4])
        a = torch.tensor([1., 0., 0., 0., .25])
        b = torch.tensor([0., 0., 1., 0., .5])
        table = value.cells(p, a, b)
        torch.testing.assert_close(table[:4], torch.eye(4))
        torch.testing.assert_close(table[4], torch.tensor([.1, .3, .3, .3]))
        self.assertTrue((table >= 0).all())
        torch.testing.assert_close(table.sum(-1), torch.ones_like(p))

    def test_identical_actions_and_marginal(self):
        x = self.cal["x"].clone()
        x[:, 2] = x[:, 0]
        info = value.predict(self.model, x)
        both, lost, gained, neither = info["four"].unbind(-1)
        self.assertFalse((lost[:, [0, 2]]+gained[:, [0, 2]]).any())
        torch.testing.assert_close(both+lost, info["joint"][:, :1].expand_as(lost))
        torch.testing.assert_close(gained+neither, 1-(both+lost))
        torch.testing.assert_close(info["joint"], info["joint"][:, :1]+info["net"])

    def test_unseen_ninth_action_cannot_predict_its_own_need(self):
        x = self.cal["x"]
        a = value.predict(self.model, x)
        b = value.predict(self.model, torch.cat([x, 1e4*x[:, :1]], 1))
        for k in ("boundary", "state"):
            torch.testing.assert_close(a[k], b[k])
        torch.testing.assert_close(a["four"], b["four"][:, :8])
        torch.testing.assert_close(a["boundary"].sum(-1), torch.ones(len(x)))

    def test_state_label_only_uses_first_eight_and_one_intersection(self):
        y = torch.zeros(3, 4, 9, dtype=torch.bool)
        y[:, :2, 8] = True
        y[0, :2, 7] = True
        y[1, 0, 1] = True
        y[1, 1, 2] = True
        y[2, 0] = True
        self.assertEqual(value.state_of(y).tolist(), [0, 1, 2])

    def test_unsupported_training_set(self):
        with self.assertRaises(ValueError):
            value.targets(dict(self.train, strict=torch.zeros_like(self.train["strict"])))
        with self.assertRaises(ValueError):
            value.targets(dict(self.train, x=self.train["x"][:, :7]))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_amd_fit(self):
        model = value.fit(self.train, self.cal)
        self.assertIn("OpenCL", model["device"])
        x = examples(12, 3)["x"]
        cpu = value.predict(self.model, x)
        gpu = value.predict(model, x)
        for k in cpu:
            torch.testing.assert_close(gpu[k], cpu[k], atol=3e-4, rtol=3e-4)


if __name__ == "__main__":
    unittest.main()
