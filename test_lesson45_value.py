"""第四十五课。手算第二推选择、改道门槛和风险加权校正。"""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import lesson45_value as value


class Lesson45Value(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(450)
        self.net = value.Horizon().eval()

    def test_no_route_information_keeps_original(self):
        x = dict(routes=torch.zeros(2, 3, 15), context=torch.zeros(2, 13))
        torch.testing.assert_close(self.net.risk.state_dict(), self.net.weighted.state_dict())
        for d in value.decide(self.net, x):
            self.assertEqual(d["choice"].tolist(), [0, 0])
        almost = torch.tensor([[0., .0000005, -.1], [0., .000002, -.1]])
        self.assertEqual(value.winner(almost).tolist(), [0, 1])

    def test_margin_scales_with_price(self):
        # 后两路只有命中分不同。改选第 1 路多 .015 分，旧方案的优先分从 .0085 升至 .020。
        v = torch.full((1, 3, 4), .5)
        v[0, :, 1] = torch.tensor([.3, .4, .2])
        risk = torch.zeros(1, 3, 2)
        self.net.margin.fill_(.01)
        with patch.object(self.net, "forward", return_value=(v.logit(), risk, risk)):
            for price, expected in ((.85, 1), (2., 0)):
                self.net.price.fill_(price)
                choices = [int(d["choice"][0]) for d in value.decide(self.net, {})]
                self.assertEqual(choices, [0, expected, expected, expected, expected])

    def test_weighted_odds_and_late_failure(self):
        # 第 1 路直接通过率最高；加入末推机会和宽度后，第 2 路 .845 超过第 1 路 .7675。
        v = torch.tensor([[.50, .2, .50, .50], [.90, .2, .95, .32], [.72, .2, .99, .95]]).repeat(2, 1, 1)
        ordinary = torch.tensor([.10, .03]).repeat(2, 3, 1)
        p = torch.tensor([[.15, .10], [.05, .03], [.14, .22]]).repeat(2, 1, 1)
        # 加权头的原始赔率是校正后赔率的 6 倍。第二局只降低第 2 路的末推漏选风险。
        p[1, 2, 1] = .03
        logits = v.logit(), ordinary.logit(), p.logit()+math.log(6.)
        with patch.object(self.net, "forward", return_value=logits):
            decisions = value.decide(self.net, {})
        # 首局扣除两种风险后，第 1 路 .735 高于第 2 路 .720；次局第 2 路回升到 .7675。
        self.assertEqual([d["choice"].tolist() for d in decisions], [[0, 0], [1, 1], [2, 2], [1, 2], [2, 2]])
        for i, d in enumerate(decisions):
            torch.testing.assert_close(d["risk"], (p if i == 3 else ordinary)[..., 0])
            torch.testing.assert_close(d["options"], v[..., 2])

    def test_round_trip_with_calibration(self):
        self.net.price.fill_(4.)
        self.net.margin.fill_(.03)
        with TemporaryDirectory() as root, patch.object(value, "WEIGHTS", Path(root)/"value.json"):
            value.save(self.net)
            restored = value.load()
        self.assertFalse(restored.training)
        torch.testing.assert_close(restored.state_dict(), self.net.state_dict(), atol=0, rtol=0)
