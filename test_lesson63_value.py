"""第63课。隔离未购买的模拟结果，并用小例子检查净增、比较对象和退路。"""
import unittest
from unittest.mock import patch

import torch

import lesson63_value as v


class Value(unittest.TestCase):
    def test_budget(self):
        active = torch.arange(262) % 3 == 1
        matched = v.draw_budget(active, 17)
        self.assertTrue(torch.equal(matched, v.draw_budget(active, 17)))
        self.assertFalse(torch.equal(matched, active))
        for x, y in zip(active.split(128), matched.split(128), strict=True):
            self.assertEqual(int(x.sum()), int(y.sum()))
        for n in (False, True):
            single = torch.tensor([n])
            self.assertTrue(torch.equal(single, v.draw_budget(single, 99)))

    def test_exact_random_reference(self):
        from lesson63_eval import random_tail
        delta = torch.tensor([1, -1, 0, 0])
        mask = torch.tensor([True, True, False, False])
        self.assertAlmostEqual(random_tail(delta, mask, 1), 2/6)
        self.assertAlmostEqual(random_tail(delta, mask, 0), 4/6)
        self.assertAlmostEqual(random_tail(delta, ~mask, -1), 1.)

    def test_learn_actual_delta(self):
        # 后两条中都有赢家。只有改选后的实际胜负能作为标签。
        raw = torch.zeros(3, 6, 3)
        score = torch.zeros(3, 6)
        score[:, 3] = 1
        top = torch.arange(9).expand(3, 9)
        ref = {"order": top[:, None].expand(3, 9, 9)}
        y = torch.zeros(3, 4, 9, dtype=torch.bool)
        y[:, 1, 4] = True
        y[0, 1, 3] = True
        y[1, 1, 0] = True
        with patch.object(v, "before", return_value=(raw, score)), patch.object(
            v, "table", return_value=({"base": raw}, {"corrected": raw, "raw": raw, "nets": raw}, score)
        ):
            data = v.example({}, {}, ref, raw, y, y[:, 0])
        self.assertEqual(data["delta"].tolist(), [1, -1, 0])

    def test_signed_gain(self):
        with patch.object(v, "predict", return_value=torch.tensor([[[.25]], [[.5]], [[.75]]])):
            self.assertEqual(v.search([], None).tolist(), [-.5, 0., .5])

    def test_conditioned_protection(self):
        model = {"calibration": {"riskCut": .25, "cuts": [.0625, .125], "uniform": .09}}
        base = torch.tensor([[1, 2, 3, 4, 0, 5, 6, 7, 8]]).expand(4, 9).clone()
        prediction = torch.zeros(4, 6, 4)
        prediction[:, 0, :3] = .625
        prediction[:, 0, 3] = torch.tensor([.25, .26, .25, .26])
        prediction[:, 4, :3] = .875
        prediction[:, 5, :3] = .5
        prediction[2, 5, :3] = .5625
        # 前三时不得读第四、五名额外精测。旧计划用第六槽廉价估值，等于门槛也拒绝。
        (_, order), status = v.protect(model, prediction, base[:, :5], base,
                                       torch.tensor([False, False, False, True]))
        self.assertEqual(status["proposal"].tolist(), [1, 1, 1, 0])
        self.assertEqual(order[:, 0].tolist(), [1, 0, 0, 0])
        self.assertEqual(status["uniform"].tolist(), [1, 1, 0, 0])

    def test_utility_and_ties(self):
        a = torch.eye(3)[None]
        self.assertEqual(v.utility(a).tolist(), [[.25, .5, .25]])
        # 未扩展时任意调高第4、5条的分数都不应翻转前三的并列决策。
        scores = torch.tensor([[.6, .7, .7, .8, 1., .3]])
        top = torch.tensor([[6, 4, 3, 5, 2]])
        pred = scores[..., None].expand(-1, -1, 4)
        for active, expected in [(False, 4), (True, 2)]:
            self.assertEqual(int(v.propose(pred, top, torch.tensor([active]))[2]), expected)


if __name__ == "__main__":
    unittest.main()
