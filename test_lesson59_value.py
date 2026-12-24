"""用可手算的开场检查第59课的对手、平局、分歧与校准边界。"""
import os
import unittest

import torch

import lesson59_value as value


def data(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 9, 50, generator=g)
    return dict(x=x, strict=torch.rand(n, 4, 9, generator=g) > .55, opponent=torch.arange(n) % 8,
                allowed=torch.arange(n) % 2 == 1, proof=torch.rand(n, 9, generator=g) > .4,
                normal=x[:, :, 1], same=x[:, :, 2], caps=x[:, :, 3:5], test=x[:, 0, :2])


class Ordering(unittest.TestCase):
    def test_training_opponent_is_chosen_before_grading(self):
        d = data(4, 3)
        d["strict"].zero_()
        y = d["strict"][:, 1]
        y[[0, 2], 8] = True
        y[[1, 2], [1, 2]] = True
        x, labels = value.duel(d)
        self.assertEqual(labels[:, 0].tolist(), [[1, 0], [0, 1], [0, 0], [0, 0]])
        self.assertEqual(value.challenge(y, d["opponent"], d["allowed"]),
                         dict(all=[15, 1], top=[1, 1], open=[0, 1]))
        d["strict"].logical_not_()
        self.assertTrue(torch.equal(x, value.duel(d)[0]))
        torch.testing.assert_close(x[:, 0, :50], d["x"][range(4), range(4)])

    def test_order_skips_ties_and_unavailable_actions(self):
        a, b, p = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 0, 1, 1, 0]]).bool()
        score = value.utility(a, b, p)
        self.assertEqual(score.tolist(), [3, 2, 1, 0, 0])
        y = torch.tensor([[0, 2, 2, 3], [3, 0, 0, 2]])
        ok = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]]).bool()
        self.assertEqual(torch.stack(value.comparisons(y, ok), 1).tolist(),
                         [[0, 1, 0], [0, 2, 0], [1, 3, 1], [1, 3, 2]])

    def test_equal_quotas_break_ties_and_change_membership(self):
        mean = torch.zeros(256)
        mean[3] = 1
        low = mean.clone()
        low[3] -= 2
        pos = value.positions({}, dict(mean=mean, lower=low), 27)
        self.assertEqual(pos[3, 1:].tolist(), [1, 128])
        for block in pos.split(128):
            self.assertEqual((block <= 2).sum(0).tolist(), [2, 2, 2])
        self.assertEqual(pos[128, 1:].tolist(), [1, 1])

    def test_online_gate_keeps_protected_wins(self):
        d = data(8, 19)
        d["strict"][:, 0, 0] = True
        d["strict"][:, 0, 1] = False
        y = value.utility(*d["strict"][:, :2].unbind(1), d["proof"])
        decision = value.calibrate(dict(proposal=torch.ones(8, dtype=torch.long), lower=torch.arange(8.)), d, y)
        self.assertEqual((decision["changes"], decision["margin"]), (0, 7.))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_gpu_matches_cpu_on_paired_fit(self):
        train, cal = data(96, 44), data(128, 88)
        results = []
        for use in (True, False):
            m = value.fit(train, cal, gpu=use)
            self.assertEqual("OpenCL" in m["device"], use)
            x = value.features(cal["x"], cal)
            results.append(value.predictions(m["models"], x, cal["allowed"]))
        for k in ("point", "members", "mean", "sd"):
            torch.testing.assert_close(results[0][k], results[1][k], atol=2e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
