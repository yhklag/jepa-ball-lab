"""用能手算的反例核对第64课的配对、计票和纠错。"""
import unittest

import torch

import lesson64_value as value
from lesson64_eval import random_control


class Pairing(unittest.TestCase):
    def test_training_targets(self):
        # 第1条与旧计划交换过胜者，第2条是重复出现的0号，第3条始终打平。
        d = dict(real=torch.tensor([[[0, 1], [1, 0], [0, 1], [0, 1]]], dtype=torch.bool),
                 routes=torch.tensor([[0, 1, 0, 2]]), x=torch.zeros(1, 3, 2, 7))
        self.assertEqual(value.targets(d["real"]).tolist(), [[[1, -1], [0, 0], [0, 0]]])
        self.assertEqual(value.inventory(d), dict(pairs=2, comparisons=4, firstFlip=1, flips=2, reversal=1, anyFlip=1))
        for boost, n in ((True, 3), (False, 1)):
            x, y = value.sample(d, torch.arange(1), 2, boost)
            self.assertEqual(len(x), 2+2*n)
            self.assertEqual((y.flatten()*2).long().bincount().tolist(), [n, 2, n])

    def test_draw(self):
        x = torch.randn(2, 9, 18, generator=torch.Generator().manual_seed(123))
        ratios = value.draw(x)
        self.assertTrue(torch.equal(ratios, value.draw(x.flip(0)).flip(0)))
        classes = ((ratios-.35)/.35*8).long().sort(1).values
        self.assertEqual(classes.tolist(), [list(range(8))]*2)

    def test_pairwise_signals(self):
        v = dict(x=torch.zeros(1, 3, 18))
        ref = dict(normal=torch.zeros(1, 3), same=torch.zeros(1, 3), rank=torch.zeros(1, 3),
                   caps=torch.zeros(1, 3, 1), conditional=torch.zeros(1, 3, 2))
        v["x"][0, 2, 16] = 1
        r = torch.tensor([[.4, .6]])
        scores = torch.tensor([[[.6, .1], [.2, .8], [.5, .2]]])
        x = value.paired(v, ref, torch.tensor([[0, 2, 1]]), scores, r)
        torch.testing.assert_close(x[..., -6], r[:, None].expand(-1, 2, -1))
        torch.testing.assert_close(x[..., -3], scores[:, 1:]-scores[:, :1])
        torch.testing.assert_close(x[:, 0, :, -2], r)

    def test_no_proposal_or_tie(self):
        routes = torch.tensor([[0, 1, 0, 2, 3, 4]])
        diff = torch.zeros(1, 5, 6, 8)
        base = torch.tensor([[1, 0, 2, 3, 4, 5, 6, 7, 8]])
        rank = value.ranking(diff.mean((1, 3)), routes, base)
        self.assertEqual(int(rank[1][0, 0]), 0)
        mapping = dict(mean=[0.]*3, std=[1.]*3, weight=[1., 0., 0., 0.])
        cal = dict(mapping=mapping, cut=.79)
        self.assertEqual(value.review(cal, diff, routes)["bin"].item(), -1)
        diff[:, :, 3] = .2
        result = value.review(cal, diff, routes)
        self.assertEqual(result["proposal"].item(), 2)
        self.assertEqual(result["votes"].item(), 1.)
        self.assertFalse(result["accepted"].item())
        rank = value.ranking(diff.mean((1, 3)), routes, base)
        order = value.protect(rank, result["accepted"])[1]
        self.assertEqual(order[0, :2].tolist(), [0, 2])

    def test_equal_random(self):
        offered = torch.tensor([0, 2, 3, 1])
        flags = torch.tensor([False, True, False, False])
        draw = value.matched_random(offered, flags, 64)
        self.assertEqual(int(draw.sum()), 1)
        self.assertFalse(draw[0])
        expected, tail = random_control(torch.tensor([0, 1, 0, -1]), offered != 0, flags, 1)
        self.assertAlmostEqual(expected, 0.)
        self.assertAlmostEqual(tail, 1/3)
        self.assertEqual(random_control(torch.zeros(4), offered < 0, ~flags & False, 0), (0., 1.))


if __name__ == "__main__":
    unittest.main()
