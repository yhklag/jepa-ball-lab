"""第68课，验证反事实标签、允许的纠错范围与保护边界。"""
import unittest
from unittest.mock import patch

import torch

import lesson68_value as value


class Correction(unittest.TestCase):
    def test_compare_excludes_ties(self):
        y = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=torch.bool)
        a = torch.zeros(4, dtype=torch.long)
        b = a+1
        label = value.compare(y, a, b)
        self.assertEqual(label.tolist(), [[1, 0], [0, 1], [0, 0], [0, 0]])
        self.assertTrue(torch.equal(label.flip(1), value.compare(y, b, a)))

    def test_correct_actual_first_within_scope(self):
        menu = dict(mask=torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1], [0, 1, 0, 1]], dtype=torch.bool),
                    first=torch.tensor([2, 0, 1]), z=torch.zeros(3, 4, 18),
                    active=torch.tensor([True, False, True]), score=torch.zeros(3, 4))
        i, j, _ = value.contest(menu)
        self.assertEqual((i.tolist(), j.tolist()), ([0, 2], [1, 3]))
        with patch.object(value, "predict", return_value=torch.tensor([[.3, .1], [.5, .5]])):
            gain, proposal = value.correction(dict(pair=[], calibration=dict(pairCut=0.)), menu)
        self.assertEqual(proposal.tolist(), [1, 0, 1])
        self.assertTrue((gain[~menu["mask"]] == 0).all())

    def test_audit_may_not_substitute_another_route(self):
        score = torch.tensor([[-2., .9, 1.5], [-2., 1.5, .9], [2., .7, .4]])
        proposal = torch.tensor([2, 1, 0])
        v, order = value.reviewed(score, proposal, torch.tensor([0., .01, .2]))
        self.assertEqual(order.tolist(), [[0, 2, 1], [1, 0, 2], [0, 1, 2]])
        self.assertTrue(torch.equal(score[:, 0], torch.tensor([-2., -2., 2.])))
        self.assertTrue((v.gather(1, order).diff(dim=1) <= 0).all())

    def test_cap_net_and_normal_budget(self):
        # 高分提议会破坏两局正常旧胜，超出20胜中的1局上限。
        y = torch.tensor([[1., 0., 1.], [1., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        p = torch.tensor([[.7, .0, .5], [.7, .0, .5], [.3, .0, .0], [.0, .1, .0]])
        rule = value.calibrate(p, y, 20)
        self.assertEqual([rule[k] for k in ("saved", "spoiled", "used", "lost")], [1, 0, 1, 0])

    def test_no_future_inputs(self):
        forbidden = {"scene", "fault", "proof", "strict", "four_strict", "choice", "fullStress",
                     "reopen", "fullWin", "fullSolo", "hit", "kind", "truth"}
        self.assertTrue(forbidden.isdisjoint(value.BASE))


if __name__ == "__main__":
    unittest.main()
