"""第58课。整局标签、无额外奖励、配对分歧和训练后端。"""
import os
import unittest

import torch

import lesson58_value as value


def examples(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 9, 50, generator=g)
    y = torch.rand(n, 4, 9, generator=g) > .5
    y[::4, 1, :8] = False
    y[::4, 1, 8] = True
    y[1::4, :2, 1] = True
    return dict(x=x, strict=y, proof=torch.rand(n, 9, generator=g) > .5,
                normal=torch.rand(n, 9, generator=g), same=torch.rand(n, 9, generator=g),
                test=torch.tensor([[.4, 0.]]).expand(n, 2))


class Value(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.data, cls.cal = examples(96, 1), examples(48, 2)
        cls.model = value.fit(cls.data, cls.cal, gpu=False)

    def test_three_conditions_must_hold_for_one_action(self):
        y = torch.ones(1, 4, 9, dtype=torch.bool)
        proof = torch.ones(1, 9, dtype=torch.bool)
        y[0, 0, 1] = y[0, 1, 2] = proof[0, 3] = False
        y[:, 2:] = False
        result = value.labels(y, proof)
        self.assertEqual(result[0, :4].tolist(), [[1, 1, 1, 1], [0, 1, 1, 0], [1, 1, 0, 0], [1, 0, 1, 0]])

    def test_same_scene_gain_loss_and_ties(self):
        d = examples(4, 2)
        cap = d["strict"][:, 1].zero_()
        cap[0, 8] = cap[1, 0] = True
        cap[2] = True
        diff, winner, raw, _ = value.training(d)
        self.assertEqual(raw[1][:, 0].tolist(), [[1, 0], [0, 1], [0, 0], [0, 0]])
        self.assertEqual(int(diff[1].sum()), 9)
        self.assertEqual(len(winner[1]), 9)
        self.assertEqual(int(winner[1].sum()), 8)
        self.assertEqual(self.model["winner"]["projection"],
                         value.last.fit(self.data, self.cal, gpu=False)["winner"]["projection"])

    def test_labels_cannot_enter_estimates(self):
        d = examples(12, 8)
        opponent = torch.arange(12) % 8
        a = value.opinions(self.model, d, d, opponent)
        d["strict"].logical_not_()
        d["proof"].logical_not_()
        b = value.opinions(self.model, d, d, opponent)
        for k in a:
            torch.testing.assert_close(a[k], b[k])
            self.assertTrue(((a[k] >= 0) & (a[k] <= 1)).all())
        self.assertTrue((a["gain"]+a["drop"] <= 1.000001).all())
        torch.testing.assert_close(a["joint"], a["members"].mean(2))

    def test_paired_uncertainty_and_equal_mean(self):
        # 同样的平均收益。第一局的绝对估值波动很大，但每个网络都支持相同增益。
        members = torch.tensor([[[.1, .2, .3, .4, .5], [.3, .4, .5, .6, .7]],
                                [[.1, .2, .3, .4, .5], [.7, .6, .5, .4, .3]]])
        d = value.disagreement(members, torch.tensor([1, 1]))
        torch.testing.assert_close(d["mean"], torch.full((2,), .2))
        self.assertEqual((d["lower"] > .1).tolist(), [True, False])
        same = value.disagreement(members, torch.zeros(2, dtype=torch.long))
        self.assertFalse(same["deltas"].any())

    def test_invalid_training_examples(self):
        d = self.data
        with self.assertRaises(ValueError):
            value.training(dict(d, proof=d["proof"][:, :8]))
        with self.assertRaises(ValueError):
            value.training(dict(d, strict=torch.zeros_like(d["strict"])))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_amd_fit(self):
        model = value.fit(self.data, self.cal)
        self.assertIn("OpenCL", model["device"])
        d = examples(12, 6)
        estimates = [value.opinions(m, d, d, torch.arange(12) % 8) for m in [model, self.model]]
        for k in estimates[0]:
            torch.testing.assert_close(estimates[0][k], estimates[1][k], atol=3e-4, rtol=3e-4)


if __name__ == "__main__":
    unittest.main()
