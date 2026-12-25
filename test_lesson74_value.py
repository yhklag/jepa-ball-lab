"""第74课。可见首推、换序等价、独胜对照和首推实际传递。"""
import os
import unittest
from contextlib import closing

import torch

import lesson74_eval as job
from lesson74_eval import value, world


class FairPlanning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = job.load_model()

    def test_image_only(self):
        op, wall = job.inputs(74101, True)
        p, v, t = world.first.opening(op)[2:5]
        a, x = world.design(p, v, t)
        old = job.lab.opening(op, wall)
        self.assertTrue(torch.equal(old[5][0]["action"], a[:, 0]))
        self.assertTrue((x[:, 1, 0] >= x[:, 0, 0]).all())
        self.assertTrue((a.norm(dim=-1) <= 1.40001).all())
        self.assertGreater(int((a[:, 0] != a[:, 1]).any(1).sum()), 0)
        active = world.opening(op, wall, a[:, 1])
        self.assertEqual(active[7][0].size(1), 16)
        self.assertTrue(torch.equal(active[5][0]["action"], a[:, 1]))
        self.assertTrue(torch.equal(world.observe(active)["contact"] > 0, active[6][0]["located"]))

    def test_permutation(self):
        g = torch.Generator().manual_seed(7401)
        a = torch.randn(23, 9, 49, generator=g)
        perm = torch.randperm(9, generator=g)
        old = value.assess(self.model, a)
        new = value.assess(self.model, a[:, perm])
        torch.testing.assert_close(old["values"][:, perm], new["values"])
        torch.testing.assert_close(old["net"], new["net"])
        for k in (0, 2, 4, 9):
            self.assertTrue(torch.equal(old["orders"][k], perm[new["orders"][k]]))
        a[:, 8] = a[:, 0]
        p, _ = value.score(self.model, a)
        self.assertTrue(torch.equal(p[:, 8], p[:, 0]))

    def test_symmetric_results(self):
        y = torch.tensor([[[0., 1., 0.], [1., 0., 0.], [1., 1., 1.]]])
        x = torch.randn(1, 3, 49)
        pair, out = value.duels(x, torch.tensor([[1, 0, 2]]), y)
        self.assertEqual(out.tolist(), [[[0., 1., 1., 0., 0., 0.], [0., 0., 1., 0., 1., 0.]]])
        self.assertTrue(torch.equal(pair, value.duels(x, torch.tensor([[1, 0, 2]]))))

    def test_only_winning_challenger_swaps(self):
        ids = torch.arange(9)[None].expand(3, -1).clone()
        net = torch.zeros(3, 8)
        net[:, 3] = .0375
        net[1:, 2] = .04
        net[2, -1] = .06
        self.assertTrue(torch.equal(value.challenge(ids, net[:, :1], .0375), ids))
        self.assertEqual(value.challenge(ids, net[:, :3], .0375)[:, 0].tolist(), [0, 3, 3])
        full = value.challenge(ids, net, .0375)
        self.assertEqual(full[:, 0].tolist(), [0, 3, 8])
        self.assertEqual(full[2].tolist(), [8, 1, 2, 3, 4, 5, 6, 7, 0])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_AMD") == "1", "显式启用 AMD GPU")
    def test_same_physics_for_every_slot(self):
        op, wall = job.inputs(74101, True)
        scene = job.lab.opening(tuple(x[:3] for x in op), wall[:3])
        a = torch.linspace(0., 1., 9)
        pool = torch.stack([a, a-1., (a*16).round()], 1)[None].expand(3, -1, -1)
        cpu = world.factors(scene, pool, None)
        with closing(job.GPU()) as gpu:
            real = world.factors(scene, pool.flip(1), gpu)
        torch.testing.assert_close(cpu, real.flip(1), rtol=1.e-4, atol=1.e-5)
        self.assertTrue(torch.isfinite(real).all())


if __name__ == "__main__":
    unittest.main()
