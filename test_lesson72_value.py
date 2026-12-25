"""第72课。后悔标签、成对方向、候选排列、停止上界与实际预演次数。"""
from contextlib import closing
import os
import unittest
from unittest.mock import patch

import torch

import lesson72_eval as job
import lesson72_value as policy


class Regret(unittest.TestCase):
    def test_loss_is_avoidable(self):
        result = torch.tensor([[[0, 1, 0], [0, 0, 0], [1, 1, 0], [0, 0, 0]]]).bool()
        regret, duel = policy.labels(result)
        self.assertEqual(regret[0, 0].tolist(), [1, 0, 0])
        self.assertEqual(regret[0, 1].tolist(), [1, 1, 0])
        self.assertEqual(regret[0, 2].sum(), 0)
        self.assertEqual(duel[0, 2, 0].tolist(), [1, 0, 0])
        self.assertEqual(duel[0, 0, 2].sum(), 0)
        self.assertEqual(duel[0, 3, 1].sum(), 0)
        self.assertEqual(policy.utility(regret, duel).argmax(1).item(), 2)

    def test_trained_probabilities_and_permutation(self):
        model = job.load_model()
        x = torch.rand(3, 4, 55, generator=torch.Generator().manual_seed(12))
        r, d = policy.estimates(model, x)
        self.assertTrue(((r >= 0) & (r <= 1)).all())
        self.assertTrue((d >= 0).all() and (d+d.transpose(1, 2) <= 1.000001).all())
        self.assertEqual(d.diagonal(dim1=1, dim2=2).sum(), 0)
        order = [0, 3, 1, 2]
        a, b = policy.estimates(model, x[:, order])
        torch.testing.assert_close(a, r[:, order])
        torch.testing.assert_close(b, d[:, order][:, :, order])

    def test_strict_stopping_bound(self):
        self.assertEqual(policy.certain(torch.tensor([.0, .0799, .08, .0801]), 2).tolist(),
                         [False, False, False, True])
        result = torch.tensor([[.02, 0., 0., 0.], [.3, .6, 0., 0.], [.7, .3, .1, .2]])
        self.assertEqual(policy.needs_fresh(result, torch.eye(4)[:1].repeat(3, 1)).tolist(), [True, True, False])

    def test_skipped_trials_never_sent_to_simulator(self):
        n = torch.arange(4)
        menu = n.repeat(4, 1)
        actions = torch.zeros(4, 4, 3)
        levels = torch.tensor([[.4, .5, .6]]).repeat(4, 1)
        start = torch.zeros_like(actions[:, :, 0])
        start[:, 0] = torch.tensor([.13, .09, .05, .01])
        calls = []

        def probe(fields, trace, rows, commands, level, panel, gpu):
            calls.append((rows.tolist(), panel[rows].tolist()))
            return torch.zeros(len(rows), 4)

        with patch.object(policy, "unique", return_value=(n, n, n)), patch.object(policy, "observed"), \
                patch.object(policy, "panel_scores", probe):
            args = None, menu, actions, levels, start
            (score, order), paths, *_ = policy.stress(*args, 9, None)
            self.assertEqual(calls, [([1, 2, 3], [0, 0, 0]), ([2, 3], [1, 1]), ([3], [2])])
            self.assertEqual((paths >= 0).sum(1).tolist(), n.tolist())
            (_, full), *_ = policy.stress(*args, 8, None)
            self.assertTrue(torch.equal(order[:, 0], full[:, 0]))
            torch.testing.assert_close(score[:, :4], start)

    @unittest.skipUnless(os.environ.get("JEPA_TEST_AMD") == "1", "需要启用 AMD OpenCL")
    def test_paired_rollouts_gpu(self):
        opened = job.env.lab.opening(*job.env.inputs(job.TEST[0], True))
        fields = policy.observed(opened)
        _, _, trace = policy.unique(opened)
        rows = torch.arange(3)
        panels = torch.arange(job.N) % 3
        actions = torch.zeros(job.N, 4, 3)
        actions[:, 1:3, 0] = 1.
        actions[:, 3, 1] = -.9
        args = fields, trace, rows, actions, torch.full((job.N,), .48), panels
        cpu = policy.panel_scores(*args, None)
        with closing(job.GPU()) as gpu:
            actual = policy.panel_scores(*args, gpu)
        torch.testing.assert_close(actual[:, 1], actual[:, 2])
        torch.testing.assert_close(actual, cpu, rtol=0, atol=1.e-5)


if __name__ == "__main__":
    unittest.main()
