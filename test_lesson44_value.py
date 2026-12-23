"""第四十四课。检查选择器的路线对称性、后悔分布与权重存取。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import lesson44_value as value


class Lesson44Value(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(444)
        self.net = value.Value().eval()
        self.x = dict(routes=torch.rand(3, 3, 8), context=torch.rand(3, 9), baseline=torch.arange(3))

    def test_permute_routes(self):
        order = torch.tensor([2, 0, 1])
        x = dict(self.x, routes=self.x["routes"][:, order], baseline=order.argsort()[self.x["baseline"]])
        for a, b in zip(value.decide(self.net, self.x), value.decide(self.net, x), strict=True):
            torch.testing.assert_close(a["choice"], order[b["choice"]])
            torch.testing.assert_close(a["weight"], b["weight"])
            for key in ("evidence", "hit", "regret"):
                torch.testing.assert_close(a[key][:, order], b[key])

    def test_same_input_same_estimate(self):
        self.x["routes"][:, 1] = self.x["routes"][:, 0]
        for key in self.x:
            self.x[key][2] = self.x[key][0]
        for d in value.decide(self.net, self.x):
            self.assertEqual(int(d["choice"][0]), int(d["choice"][2]))
            for key in ("evidence", "hit", "regret"):
                torch.testing.assert_close(d[key][:, 0], d[key][:, 1])
                torch.testing.assert_close(d[key][0], d[key][2])

    def test_four_policies_and_serious_regret(self):
        # 取证机会 4%，价格 1.5 对应动态权重 2/7。两局只有第三条路线的后悔分布变化。
        self.net.price.fill_(1.5)
        routes = torch.zeros(2, 3, 8)
        routes[..., 2:5] = torch.tensor([[.1, .6, .1], [.3, .95, .3], [.2, .2, .2]])
        x = dict(routes=routes, baseline=torch.tensor([2, 2]))
        logits = torch.logit(torch.tensor([[[.9, .1], [.8, .6], [.1, .95]]]).repeat(2, 1, 1))
        chance = torch.logit(torch.full((2, 1), .04))
        # 首局第三路的后悔均值 .14 比第二路的 .15 小，但有 20% 的重后悔风险。
        p = torch.tensor([[[1., 0., 0., 0., 0.], [0., 1., 0., 0., 0.], [.8, 0., .2, 0., 0.]]]).repeat(2, 1, 1)
        p[1, 2] = p[1, 1]
        with patch.object(self.net, "forward", return_value=(logits, chance, p.log())):
            decisions = value.decide(self.net, x)
        self.assertEqual([d["choice"].tolist() for d in decisions], [[2, 2], [0, 0], [2, 2], [1, 2]])
        expected = [[.27, 0., .25], [0., .01, .5525], [2.65/7, .35/7, 0.], [0., .15, .14]]
        for d, regrets, weight in zip(decisions, expected, (1/1.2, .85, 2/7, 2/7), strict=True):
            torch.testing.assert_close(d["regret"][0], torch.tensor(regrets))
            torch.testing.assert_close(d["weight"], torch.full((2,), weight))

    def test_json_round_trip_includes_price(self):
        self.net.price.fill_(3.5)
        with TemporaryDirectory() as root, patch.object(value, "WEIGHTS", Path(root)/"value.json"):
            value.save(self.net)
            restored = value.load()
        self.assertFalse(restored.training)
        self.assertEqual(float(restored.price), 3.5)
        torch.testing.assert_close(restored.state_dict(), self.net.state_dict(), atol=0, rtol=0)
