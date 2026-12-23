"""第四十七课。对同一前缀换一步，再按冻结策略结算后续。"""
import unittest

import torch

from lesson47_value import COUNT, Panel, bootstrap, follow, take


class PairValueTest(unittest.TestCase):
    def test_one_change_then_replan(self):
        # 严格通过、进球。两个首推都有满分叶子，冻结策略实际各得一项。
        y = torch.zeros(1, 2, 3, 3, 2, dtype=torch.long)
        y[0, 0, 0, 0] = 1
        y[0, 0, 1, 0, 0] = 1
        y[0, 0, 2, 1, 1] = 1
        y[0, 1, 0, 2] = 1
        y[0, 1, 1, 2, 0] = 1
        c1 = torch.zeros(1, 2, 4, dtype=torch.long)
        c2 = torch.zeros(1, 2, 3, 4, dtype=torch.long)
        c1[0, :, 3] = torch.tensor([2, 1])
        c2[0, :, :, 3] = torch.tensor([[2, 0, 1], [2, 2, 0]])
        data = dict(c1=c1, c2=c2, strict=y[..., 0].bool(), hit=y[..., 1].bool())
        self.assertTrue(torch.equal(follow(data, 2, 3), y))
        middle = follow(data, 1, 3)
        self.assertEqual(middle.tolist(), [[[[0, 0], [1, 0], [0, 1]],
                                            [[1, 1], [1, 0], [0, 0]]]])
        self.assertEqual(take(middle, torch.tensor([[1, 0]])).tolist(), [[[1, 0], [1, 1]]])
        self.assertEqual(follow(data, 0, 3).tolist(), [[[0, 1], [1, 0]]])

    def test_resample_six_worlds_together(self):
        n = 4
        ids = bootstrap(2*6*n, n, 47000).reshape(2*n, 6)
        start = ids[:, :1]
        self.assertTrue(((start//n) % 6 == 0).all())
        self.assertTrue(torch.equal(ids, start+n*torch.arange(6)))
        self.assertLess(start.unique().numel(), 2*n)

    def test_reversing_a_change_and_staying(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(470)
            panel = Panel().eval()
            for stage, shape in enumerate(((2, 2, 19), (2, 2, 3, 28), (2, 2, 3, 3, 17))):
                x = torch.randn(shape)
                scores = torch.randn(*shape[:-1], 4)
                old = torch.zeros(shape[:-2], dtype=torch.long)
                new = old.clone()
                new[1] = shape[-2]-1
                fwd = panel.predict(stage, x, scores, old, new)
                rev = panel.predict(stage, x, scores, new, old)
                self.assertEqual(fwd.shape, (*old.shape, COUNT, 3))
                self.assertEqual(fwd[0].count_nonzero().item(), 0)
                self.assertTrue((fwd[1, ..., :2] > 0).all())
                self.assertTrue((fwd[1, ..., 2] != 0).any())
                torch.testing.assert_close(fwd[..., :2], rev[..., [1, 0]])
                torch.testing.assert_close(fwd[..., 2], -rev[..., 2])


if __name__ == "__main__":
    unittest.main()
