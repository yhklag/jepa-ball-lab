"""第60课。用可手算的候选和独立开场检查名单、标签与头部学习。"""
import os
import unittest

import torch

import lesson60_value as value
from lesson59_value import features
from test_lesson59_value import data


class Complement(unittest.TestCase):
    def test_conditions_resolve_a_tied_total(self):
        normal = torch.tensor([[True, False]])
        cap = ~normal
        proof = torch.zeros_like(cap)
        self.assertEqual(value.last.utility(normal, cap, proof).tolist(), [[1, 1]])
        y = value.labels(normal, proof, cap)
        valid = torch.ones_like(cap)
        phi = torch.eye(2)[None]
        # 常数列与真实隐层相同，配对作差后为0。
        phi = torch.cat([torch.ones(1, 2, 1), phi], 2)
        scores = (phi @ value.solve_pairs(phi, y, valid, None))[0]
        self.assertGreater(scores[0, 0], scores[1, 0])
        self.assertLess(scores[0, 2], scores[1, 2])
        self.assertFalse(scores[:, [1, 3]].any())

    def test_complement_fills_a_gap_and_respects_rejection(self):
        v = torch.zeros(1, 9, 5, 4)
        v[0, 0, :, 0] = .6
        v[0, 1, :, 0] = .8
        v[0, 2, :, 0] = .7
        v[0, 7, :, 2] = .4
        v[0, 8] = 1
        rank = torch.tensor([[0., 7, 6, 5, 4, 3, 2, 1, 8]])
        valid = torch.arange(9)[None] < 8
        plain, diverse, gains = value.complement(v, rank, valid)
        self.assertEqual(plain.tolist(), [[1, 2, 3, 4, 5]])
        self.assertEqual(diverse.tolist(), [[1, 7, 2, 3, 4]])
        torch.testing.assert_close(gains, torch.tensor([[.05, .1, 0., 0., 0.]]))
        for k in (1, 2, 3, 5):
            menu = value.shortlist(diverse, k)
            self.assertTrue(menu[0, 0] and not menu[0, 8])
            self.assertEqual(int(menu.sum()), k+1)

    def test_keeps_network_disagreement_for_coverage(self):
        v = torch.zeros(1, 9, 2, 4)
        v[0, 1, 0] = 1
        v[0, 2, 0] = 1
        v[0, 3, 1] = 1
        rank = -torch.arange(9)[None].float()
        _, diverse, gains = value.complement(v, rank, torch.ones_like(rank).bool())
        self.assertEqual(diverse[0, :2].tolist(), [1, 3])
        self.assertEqual(gains[0, :2].tolist(), [.5, .5])

    def test_training_heads_never_see_own_labels(self):
        # 原开场重复出现，改动同一半的所有胜负后，该半的头部集合必须不变。
        ids = torch.tensor([0, 1, 4, 5, 6, 1, 7, 3])
        phi = torch.randn(8, 9, 7, generator=torch.Generator().manual_seed(16))
        phi[:, :, 0] = 1.
        valid = torch.arange(9)[None] < (8+ids[:, None] % 2)
        y = value.targets(data(8, 29))[ids]
        before = value.cross_fit(phi, y, valid, ids, None)
        y[ids < 4] = ~y[ids < 4]
        after = value.cross_fit(phi, y, valid, ids, None)
        self.assertTrue(torch.equal(before[ids < 4], after[ids < 4]))
        self.assertTrue((before.sum(1) == 3).all())
        self.assertFalse((before & ~valid).any())

    def test_weight_is_four_only_inside_head(self):
        # 两个开场同样的输入，标签相反。只给第一局前排的配对加权。
        phi = torch.tensor([[[1., 1.], [1., 0.]], [[1., 1.], [1., 0.]]])
        y = torch.tensor([[[1], [0]], [[0], [1]]]).bool()
        valid = torch.ones(2, 2).bool()
        head = torch.tensor([[1, 1], [1, 0]]).bool()
        self.assertEqual(value.solve_pairs(phi, y, valid, None)[1].item(), 0.)
        self.assertAlmostEqual(value.solve_pairs(phi, y, valid, None, head)[1].item(), 3/5.1, places=5)

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_paired_gpu_and_cpu(self):
        from lesson60_eval import references
        previous, _ = references()
        train, cal = data(96, 60), data(128, 123)
        z = features(cal["x"], cal)
        valid = torch.arange(9)[None] < 8+cal["allowed"][:, None]
        rank = value.last.predictions(previous["models"], z, cal["allowed"])["rank"]
        results = []
        for use in (True, False):
            model = value.fit(train, cal, previous, gpu=use)
            self.assertEqual("OpenCL" in model["device"], use)
            results.append(value.predict(model["models"], z, rank, valid))
        for k in ("estimates", "conditional", "focused"):
            torch.testing.assert_close(results[0][k], results[1][k], atol=3e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
