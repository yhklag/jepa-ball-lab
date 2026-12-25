"""第71课小型反例。训练标签、现场可见信息、预算流向分别检查。"""
import unittest
from unittest.mock import patch

import torch

import lesson71_value as policy


class RouteValue(unittest.TestCase):
    def test_candidate_must_rescue_whole_partial_menu(self):
        # 第1局旧名单已能赢，第2局只有末位能赢。未获准的8号永远不作标签。
        cap = torch.zeros(2, 9, dtype=torch.bool)
        cap[:, [7, 8]] = True
        cap[0, 1] = True
        x = torch.zeros(2, 9, 56)
        x[:, :, 0] = torch.arange(9)
        x[1, :, 1] = 1
        data = dict(x=x, valid=torch.tensor([8, 8]), pair=torch.tensor([[0, 1], [0, 1]]),
                    normal=~cap, cap=cap, proof=cap.clone())
        (rows, gain), (candidates, y) = policy.examples(data).values()
        self.assertTrue((rows[:, 0] < 8).all() and (candidates[:, 0] < 8).all())
        self.assertEqual(len(rows), 2*(6+5))
        expected = (rows[:, 1] == 1) & (rows[:, 0] == 7)
        self.assertTrue(torch.equal(gain[:, 0].bool(), expected))
        self.assertEqual(y[0].tolist(), [1, 0, 0, 1, 0, 0])
        self.assertTrue((y.view(-1, 3, 2).sum(2) <= 1).all())
        cap[:, 0] = True
        new = policy.examples(data)
        self.assertEqual(new["gain"][1].sum(), 0)
        self.assertEqual(new["risk"][1][1].tolist(), [0, 1, 0, 0, 0, 0])

    def test_priority_is_evidence_sensitive(self):
        risk = torch.zeros(1, 4, 6)
        net = torch.tensor([[0., -.02, -.20, -.22]])
        n = torch.tensor([[0, 2, 2, 2]])
        no = torch.zeros_like(net)
        p = policy.priority(net, risk, n, no, no)
        self.assertEqual(p.argmax().item(), 0)
        # 第三条分差虽大，前两次预演剧烈波动，会改变分配结果。
        variability = no.clone()
        variability[0, 3] = 1.5
        self.assertEqual(policy.priority(net, risk, n, no, variability).argmax().item(), 2)

    def test_no_hidden_extra_trials(self):
        # 把物理预演换为计数器。每一步只能查询同倍率的0号和一条备选。
        actions = torch.zeros(2, 4, 3)
        actions[:, :, 0] = torch.arange(4)
        x = torch.zeros(2, 9, 56)
        draws, random = policy.schedule(x)
        self.assertTrue(torch.equal(draws[0], draws[1]))
        self.assertTrue(torch.equal(random[0], random[1]))
        self.assertEqual(len(torch.unique(((draws[0]-.35)*9/.35).floor())), 9)
        net, risk = torch.zeros(2, 4), torch.zeros(2, 4, 6)
        for mode in (7, 8, 9):
            calls = []

            def forecast(opened, pair, test, gpu):
                self.assertEqual(pair.shape, (2, 2, 3))
                self.assertTrue((pair[:, 0, 0] == 0).all())
                self.assertTrue((test[:, 1] == 0).all())
                self.assertTrue(torch.equal(test[:, 0], draws[:, len(calls)]))
                calls.append(pair[:, 1, 0].long())
                return pair[:, :, 0]*test[:, :1]/4

            with patch.object(policy, "matched", forecast):
                scores, slots, diff, budget = policy.pressure(None, actions, risk, net, draws, random, mode, None)
            self.assertEqual(len(calls), 9)
            self.assertTrue(torch.equal(torch.stack(calls, 1), slots))
            self.assertTrue((budget.sum(1) == 18).all())
            torch.testing.assert_close(diff, slots*draws/4)
            self.assertTrue((scores[:, 0] == 0).all())


if __name__ == "__main__":
    unittest.main()
