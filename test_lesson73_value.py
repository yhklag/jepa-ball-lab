"""第73课。检验封存时点、扩池前不可见的信号、对决方向及预演一致性。"""
from contextlib import closing
import os
import unittest
from unittest.mock import patch

import torch

import lesson73_eval as job
import lesson73_value as value


class Hypotheses(unittest.TestCase):
    def test_freeze_before_checking(self):
        opened = job.env.lab.opening(*job.env.inputs(job.HISTORY[0], True))
        trace = opened[8][0][:6]
        expected = value.validate(trace)
        # 第5帧开始改变观测终点，第4帧末相机状态不变。
        changed = trace.clone()
        changed[:, 4:, 4] += 2.
        newer = value.validate(changed)
        for key in ("walls", "predicted"):
            torch.testing.assert_close(expected[key], newer[key], rtol=0, atol=0)
        self.assertFalse(torch.equal(expected["errors"], newer["errors"]))
        # 只改最后四帧可以改变检验成绩，不能改变假设权重。
        later = trace.clone()
        later[:, 12:, 4] += 8.
        checked = value.validate(later)
        self.assertFalse(torch.equal(expected["check"], checked["check"]))
        torch.testing.assert_close(expected["weight"], checked["weight"], rtol=0, atol=0)
        torch.testing.assert_close(expected["weight"].view(6, 2, 18).sum(2), torch.full((6, 2), .5))

    def test_unseen_candidates_do_not_influence_gate(self):
        menu = torch.tensor([[0, 5, 7, 2], [0, 2, 8, 7]])
        info = dict(menu=menu, valid=torch.tensor([8, 9]), x=torch.rand(2, 9, 55), check=torch.rand(2, 2),
                    forecast=torch.rand(2, 3, 9), weight=torch.rand(2, 36), errors=torch.rand(2, 36),
                    base=torch.rand(2, 9))
        before = value.gate_features(info)
        other = torch.ones(2, 9, dtype=torch.bool).scatter_(1, menu, False)
        info["base"][other] = torch.nan
        info["x"][other] = torch.nan
        info["forecast"].transpose(1, 2)[other] = torch.nan
        torch.testing.assert_close(before, value.gate_features(info), rtol=0, atol=0)

    def test_only_open_rows_pay_for_expansion(self):
        info = dict(menu=torch.tensor([[0, 1, 4, 7]]*4), valid=torch.tensor([8, 9, 9, 8]),
                    pool=torch.zeros(4, 9, 3), base=torch.zeros(4, 9), forecast=torch.full((4, 3, 9), -1.),
                    x=torch.zeros(4, 9, 55), levels=torch.ones(4, 3))
        use = torch.tensor([True, True, False, False])
        calls = []

        def measure(fields, trace, vision, rows, cmd, levels, gpu, modes):
            calls.append((rows.tolist(), cmd.size(1)))
            return torch.ones(len(cmd), 1, cmd.size(1))

        with patch.object(value, "invite", lambda *args: torch.zeros_like(args[-1]).float()), \
                patch.object(value, "simulate", measure):
            value.expand(None, info, (None, None), use, None)
        self.assertEqual(calls, [([0], 4), ([1], 5)])
        self.assertEqual(info["forecast"][0, 2, 8], -1.)
        self.assertTrue((info["forecast"][~use] == -1.).all())

    def test_strict_exchange_and_ties(self):
        score = torch.tensor([[.5, .5, .5, .2], [.7, .6, .6, .2], [.8, .7, .5, .1]])
        model = dict(calibration=dict(margin=.05))
        with patch.object(value, "correction", return_value=(None, torch.tensor([.07, .06, .05]))):
            adjusted, *_ = value.correct(model, None, score)
        expected = torch.tensor([[1, 0, 2, 3], [1, 0, 2, 3], [0, 1, 2, 3]])
        self.assertTrue(torch.equal(value.ordered(adjusted), expected))
        self.assertTrue(torch.equal(value.ordered(adjusted[:, None])[:, 0], expected))

    @unittest.skipUnless(os.environ.get("JEPA_TEST_AMD") == "1", "显式启用 AMD GPU")
    def test_weighting_matches_cpu_and_uniform(self):
        opened = job.env.lab.opening(*job.env.inputs(job.HISTORY[0], True))
        _, _, trace = value.unique(opened)
        vision = value.validate(trace)
        vision["weight"].fill_(1/36)
        cmd = torch.tensor([[[1., .1, 3.], [-.7, 0., 6.]]]*3)
        levels = torch.tensor([[.4, .51, .67]]*len(trace))
        args = value.observed(opened), trace, vision, torch.arange(3), cmd, levels
        cpu = value.simulate(*args, None, (0, 1, 2))
        with closing(job.GPU()) as gpu:
            actual = value.simulate(*args, gpu, (0, 1, 2))
            fixed = value.simulate(*args, gpu, (0,))
        torch.testing.assert_close(actual, cpu, rtol=0, atol=1.e-5)
        torch.testing.assert_close(actual[:, :1], fixed)
        torch.testing.assert_close(actual[:, 1], actual[:, 2])


if __name__ == "__main__":
    unittest.main()
