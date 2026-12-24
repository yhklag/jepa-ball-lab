"""第61课的复核信息、净收益和长历史回退测试。"""
from contextlib import closing
import os
import unittest
from unittest.mock import patch

import torch

from lesson43_plan import GPU, forecast, history_events
import lesson61_value as v


class Review(unittest.TestCase):
    def test_paired_stratified_draw(self):
        x = torch.zeros(3, 9, 50)
        x[2, 0, 3] = .47
        ratios = v.draw(x)
        self.assertTrue(torch.equal(ratios[0], ratios[1]))
        self.assertFalse(torch.equal(ratios[0], ratios[2]))
        bins = ((ratios-.35)*8/.35).floor().sort(1).values
        self.assertTrue(torch.equal(bins, torch.arange(8).expand(3, 8)))
        pool = torch.randn(3, 3, 3)

        def fake(opened, actions, tests, gpu):
            self.assertTrue(torch.equal(actions, pool))
            self.assertFalse(tests[:, 1].any())
            return tests[:, :1].expand(-1, 3)

        with patch.object(v, "matched", side_effect=fake):
            result = v.pressure(None, pool, ratios, None)
            self.assertTrue(torch.equal(result, ratios[:, None].expand(-1, 3, -1)))

    def test_ablation_isolates_context_and_first_draw(self):
        data = dict(x=torch.randn(8, 3, 65), stress=torch.rand(8, 3, 8))
        before = v.inputs_for(data)
        data["x"][:, 2, 25] += 1
        after = v.inputs_for(data)
        self.assertTrue(torch.equal(before[0][:, 0], after[0][:, 0]))
        self.assertFalse(torch.equal(before[1][:, 0], after[1][:, 0]))
        data["stress"][:, :, 1:] += .1
        for i, x in enumerate(v.inputs_for(data)):
            self.assertEqual(torch.equal(after[i], x), i != 3)

    def test_supervision_is_actual_difference(self):
        y = torch.randint(2, (64, 3, 3)).bool()
        gains, losses = v.effects(y).view(-1, 2, 3, 2).unbind(3)
        self.assertFalse((gains*losses).any())
        torch.testing.assert_close(gains-losses, y[:, 1:].float()-y[:, :1].float())

    def test_gate_keeps_original_on_equality(self):
        order = torch.tensor([5, 2, 1, 3, 4, 0, 6, 7, 8]).expand(3, 11, 9)
        net = torch.tensor([[.1, -.1], [.2, .2], [-.1, .3]])
        ref = dict(order=order, scores=order.float(), counts=torch.full((3, 11), 9))
        result = v.rerank(ref, dict(top3=order[:, 8, :3]), [torch.zeros(3, 3)]*4, net, .1)
        self.assertEqual(result["choice"][:, 8].tolist(), [5, 2, 1])
        self.assertEqual(result["choice"][:, 7].tolist(), [2, 2, 1])

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_long_trace_does_not_truncate_or_change_neighbor(self):
        trace = torch.zeros(2, 48, 6)
        trace[:, :, 0] = 15
        trace[:, :, 1] = 16
        trace[1, 26:, 5] = 1
        walls = torch.tensor([16., 10., 22., .08, 20., 32., 1.]).expand(2, 4, 7)
        packed = history_events(trace, walls)
        self.assertEqual(packed[:, 0, 7].tolist(), [0, 22])
        self.assertEqual(packed[1, 0, 8+2*21].item(), 48.)
        p = torch.tensor([[9., 15.], [8., 20.]])
        v0 = torch.full_like(p, .3)
        args = (p, v0, p+2, packed, torch.zeros(2, 5, 2), 48)
        with closing(GPU()) as gpu:
            mixed, cpu = forecast(*args, gpu), forecast(*args, None)
        torch.testing.assert_close(mixed, cpu, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
