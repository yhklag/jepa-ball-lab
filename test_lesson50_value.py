"""验证配对、时间边界、故障强度与末推的反事实标签。"""
import unittest

import torch

from lesson50_value import (handoff, labels, load, paired, predict, prior, select, tail_choices)
from lesson50_world import N, TEST, disturb, disturbance, lab, resources, tree


class CounterfactualTests(unittest.TestCase):
    def test_faults_are_stratified_and_paired(self):
        f, r, a = (torch.cat(rows) for rows in zip(*(disturbance(N, s) for s in TEST), strict=True))
        self.assertEqual(f.bincount().tolist(), [0, N, N, N])
        self.assertTrue(((r[f == 1] >= .35) & (r[f == 1] < .7)).all())
        self.assertTrue(((a[f == 3].abs() >= 20) & (a[f == 3].abs() < 45)).all())
        self.assertTrue((a < 0).any() and (a > 0).any())
        x = torch.tensor([[1., 0.]]).expand(len(f), 2)
        y = disturb(x, r, a)
        torch.testing.assert_close(y.norm(dim=1), r)
        torch.testing.assert_close(y[f == 2], torch.zeros(N, 2))
        torch.testing.assert_close(torch.rad2deg(torch.atan2(y[f == 3, 1], y[f == 3, 0])), a[f == 3])

    def test_no_credit_for_a_tie(self):
        before = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])
        after = before[[1, 0, 2, 3]]
        self.assertEqual(paired(before, after).tolist(),
                         [[0, 1, 1, 0], [1, 0, 0, 1], [0]*4, [0]*4])

    def test_ownership_even_with_same_action(self):
        y = torch.zeros(1, 2, 3, 3, dtype=torch.bool)
        y[0, 0, 1, 2] = True
        tails = torch.zeros(1, 2, 3, 2, dtype=torch.long)
        tails[..., 1] = 2
        scores, change, corrections = labels(dict(strict=y, hit=~y), torch.tensor([1]),
                                              torch.tensor([[1, 1]]), tails)
        self.assertEqual(scores.tolist(), [[1, 0, 0, 1]])
        self.assertEqual(change.tolist(), [[0, 1, 1, 0]])
        self.assertEqual(corrections[0, 0, 1, 0, 2].tolist(), [1, 0, 0, 1])
        self.assertEqual(corrections[0, 0, 1, 1, 2].tolist(), [0]*4)

    def test_time_and_referee_boundary(self):
        op, w = lab.exam(3, 501, 4)
        d = tree(lab.interactive(), resources(), op, w, torch.full((3,), 4), *disturbance(3, 501))
        ctrl = prior.load()
        nets, settings = load()
        visible = {k: d[k] for k in ("first", "x0", "x1", "c1")}
        base, actions, _ = handoff(visible, ctrl)
        visible.update({k: d[k] for k in ("x2", "c2", "planned", "executed")})
        p = predict(visible, ctrl, nets)
        self.assertTrue(torch.equal(p["base"], base))
        self.assertTrue(torch.equal(p["actions"], actions))
        plan = select(visible, p, settings)
        altered = dict(visible)
        for k in ("x2", "c2", "executed"):
            altered[k] = visible[k].flip(1)
        pred = predict(altered, ctrl, nets)
        actual = select(altered, pred, settings)
        for k in ("owner", "mid", "score"):
            torch.testing.assert_close(plan[k], actual[k])
        torch.testing.assert_close(plan["tail"].flip(1), actual["tail"])
        self.assertTrue(torch.equal(d["planned"], d["executed"][:, 0]))
        for i in (5, 6):
            self.assertTrue(torch.equal(tail_choices(visible, p, i)[:, 0], p["tails"][:, 0]))
            self.assertTrue(torch.equal(plan["mid"][:, i], plan["mid"][:, 4]))


if __name__ == "__main__":
    unittest.main()
