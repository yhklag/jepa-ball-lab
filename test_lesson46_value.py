"""第四十六课。核对同级信用、后继策略回传和三推的四组决策。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import lesson46_value as value


class Lesson46Value(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(460)
        self.net = value.Controller().eval()

    def test_credit_excludes_the_action_itself(self):
        v = torch.tensor([[[1., .2], [0., .4], [.5, .9]]])
        torch.testing.assert_close(value.siblings(v), torch.tensor([[[.75, -.45], [-.75, -.15], [0., .6]]]))
        torch.testing.assert_close(value.siblings(v[:, :2]), torch.tensor([[[1., -.2], [-1., .2]]]))

    def test_return_follows_policy_at_each_prefix(self):
        # 两个前缀都有双赢路线，但各自选择了只进球、只通过的路线。
        v = torch.tensor([[[[1., 1.], [0., 1.], [0., 0.]], [[0., 0.], [1., 1.], [1., 0.]]]])
        picked = value.next_return(v, torch.tensor([[1, 2]]))
        self.assertEqual(picked.tolist(), [[[0., 1.], [1., 0.]]])
        self.assertEqual(value.next_return(picked, torch.tensor([0])).tolist(), [[0., 1.]])

    def test_opening_probe_value_and_credit_can_disagree(self):
        x = torch.zeros(1, 2, 19)
        x[0, :, 0] = torch.tensor([.1, .85])
        q = torch.tensor([[[.6, .6], [.7, .25]]])
        credit = torch.tensor([[[.5, .2], [-.5, -.2]]])
        self.net.price[0] = 1.
        self.net.margin[0] = 0.
        with patch.object(self.net.stages[0], "forward", return_value=(q.logit(), credit)):
            choices, scores = self.net(0, x, torch.tensor([0]))
        self.assertEqual(choices.tolist(), [[0, 1, 1, 0]])
        # 第一路的相对收益为 (-.1, .35)，混合信用后为 (.2, .275)。
        expected = torch.tensor([[[1., .1, .69, .24125], [0., .85, .7375, -.24125]]])
        torch.testing.assert_close(scores, expected)

    def test_probe_only_changes_opening(self):
        for stage, width in ((1, 28), (2, 17)):
            x = torch.zeros(2, 3, width)
            x[:, 0, 0] = 1.
            old = torch.tensor([1, 2])
            choices, scores = self.net(stage, x, old)
            self.assertEqual(choices[:, :2].tolist(), [[1, 1], [2, 2]])
            torch.testing.assert_close(scores[..., 0], scores[..., 1])

    def test_round_trip_with_per_stage_calibration(self):
        self.net.price.copy_(torch.tensor([.85, 2., 5.]))
        self.net.margin.copy_(torch.tensor([.025, 0., .01]))
        with TemporaryDirectory() as root, patch.object(value, "WEIGHTS", Path(root)/"value.json"):
            value.save(self.net)
            restored = value.load()
        self.assertFalse(restored.training)
        torch.testing.assert_close(restored.state_dict(), self.net.state_dict(), atol=0, rtol=0)
        for stage, (routes, width) in enumerate(((2, 19), (3, 28), (3, 17))):
            x = torch.randn(2, routes, width)
            old = torch.tensor([0, routes-1])
            torch.testing.assert_close(restored(stage, x, old), self.net(stage, x, old), atol=0, rtol=0)
