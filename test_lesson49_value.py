"""第49课。保证首推只依赖开场，并区分算出有解和亲自走通。"""
import unittest

import torch

from lesson49_eval import diagnostic, fallback
from lesson49_value import Opening, assemble, freeze, outcomes, predict, scores, select
from lesson48_value import Continuation
from test_lesson48_value import sample
from test_lesson49_report import empty_tree

S = dict(goal=.1, fee=.5, option=.25, repair=.5, margin=.05)


class FirstMoveTest(unittest.TestCase):
    def test_three_rules_and_uncertainty(self):
        pred = torch.zeros(4, 5, 2, 5)
        pred[:, :, 0, 0] = .55
        pred[:, :, 1, 0] = .51
        pred[0, :, 1, 2] = .4
        pred[1:, :, 1, 3] = .9
        pred[2:, :, 1, 0] = .4
        pred[3, :2, 1, 0] = .1
        pred[3, 2:, 1, 0] = .6
        info = scores(pred, S)
        self.assertEqual(info["uncertain"].tolist(), [True, True, False, True])
        self.assertEqual(select(info)[:, 2:].tolist(), [[0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(float(info["score"][2, 1]), .4)
        # 风险罚分会影响长期分，进球奖励方向相反。
        pred[0, :, 1, 4] = .5
        pred[0, :, 1, 1] = .7
        self.assertAlmostEqual(float(scores(pred, S)["value"][0, 1]), .33, places=5)

    def test_second_chance(self):
        d = empty_tree(1, 2)
        d["strict"][0, 0, :, 1] = True
        d["strict"][0, 1, 0:2, 0] = True
        d["unique1"][0, 0, 2] = False
        d["c2"][0, 0, :, 0] = 1
        frozen = dict(c0=torch.zeros(1, dtype=torch.long), c1=d["c1"][..., 1], c2=d["c2"][..., 1])
        # 第一条路线存在两个有解动作，但固定控制器都会选错末推。
        self.assertEqual(outcomes(d, frozen).tolist(), [[[0, 0, 1, 0, 1], [1, 0, 1, 1, 0]]])
        z = assemble(d, frozen, torch.tensor([[0, 1, 0, 1, 1]]))
        measures = fallback(z)
        self.assertEqual(measures[0]["expected"], 0.)
        self.assertEqual(measures[-1]["expected"], .5)
        self.assertEqual(diagnostic(z, dict(uncertain=torch.tensor([True])))["changed"], 0)

    def test_fixed_handoff(self):
        d = sample()
        d["c0"].zero_()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(493)
            net = Continuation(True).eval()
        settings = dict(goal=.1, fee=[.15, .08], margin=100., evidence=1.)
        a = freeze(d, (net, settings))
        b = freeze(d, (net, settings), swap=True)
        self.assertEqual(a["c1"].tolist(), [[0, 1], [0, 1]])
        self.assertEqual(b["c1"].tolist(), [[1, 0], [1, 0]])
        self.assertTrue(torch.equal(a["c2"][:, 0], b["c2"][:, 1]))
        self.assertTrue(torch.equal(a["c2"][:, 1], b["c2"][:, 0]))

    def test_opening_blind_to_referee_and_future(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(498)
            nets = [Opening() for _ in range(5)]
            x = torch.randn(2, 2, 19)
            x[1] = x[0]
            pred = predict(nets, x)
        self.assertTrue(torch.equal(pred[0], pred[1]))
        d = sample()
        d["x0"] = x
        initial = select(scores(pred, S))
        d["x1"].fill_(-1)
        d["x2"].fill_(52)
        d["truth"] = torch.tensor([0, 4])
        d["strict"] = torch.ones(2, 2, 3, 3, dtype=torch.bool)
        self.assertTrue(torch.equal(initial, select(scores(predict(nets, d["x0"]), S))))


if __name__ == "__main__":
    unittest.main()
