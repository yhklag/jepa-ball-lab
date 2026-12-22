"""第三十一课接线实验。验证边际匹配、观测时序、修正公式和统计分母。"""
import os
import unittest

import torch

import lesson31_wiring as wire


class Lesson31WiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_same_marginal_different_dependence(self):
        rates = wire.likelihood("cpu")
        torch.testing.assert_close(rates.sum(1), torch.ones(3, 7))
        for bit in (4, 2, 1):
            marginal = rates[:, (torch.arange(8) & bit) != 0].sum(1)
            torch.testing.assert_close(marginal, marginal[0, 0].expand_as(marginal))
        # 第一轮测主门、B、C。只有与 B 共用时，主门和 B 同亮率才超过独立乘积。
        together = rates[0, 6:].sum(0)
        self.assertEqual((together > marginal[0, 0]**2 + .01).tolist(),
                         [False, True, False, False, True, True, False])

    def test_paid_prefix_and_transition(self):
        old, new, change, bits, baseline = wire.trials(31, "cpu", 36)
        self.assertTrue((old != new).all())
        self.assertTrue((change >= wire.WINDOW).all())
        self.assertTrue((change + wire.WINDOW <= wire.ROUNDS).all())
        self.assertEqual(bits.shape, (wire.ROUNDS, 36, 3))
        before = torch.arange(wire.ROUNDS)[:, None] < change
        self.assertTrue(torch.equal(bits[before], baseline[before]))
        prob = wire.follow(bits)
        self.assertTrue(torch.equal(prob[before], wire.follow(baseline)[before]))
        torch.testing.assert_close(prob.sum(-1), torch.ones_like(prob[..., 0]))
        self.assertFalse(prob[:, :, 0, [0, 4, 5, 6]].any())
        # 独立构造转移矩阵，先预测再按本轮三位读数更新。
        transition = torch.full((7, 7), wire.HAZARD / 6)
        transition.fill_diagonal_(1 - wire.HAZARD)
        rates = wire.likelihood("cpu")
        p = torch.full((7,), 1/7)
        for t, (a, b, c) in enumerate(bits[:, 0].int().tolist()):
            p = (p @ transition) * rates[t % 3, 4*a + 2*b + c]
            p = p / p.sum()
            torch.testing.assert_close(prob[t, 0, 2], p)

    def test_recovery_denominator_and_demo(self):
        result = wire.summarize(31009, "cpu")
        demo, common, groups = (result[k] for k in ("demo", "common", "byType"))
        self.assertEqual(sum(g["n"] for g in groups), result["n"])
        self.assertEqual(sum(g["eligible"] for g in groups), common["eligible"])
        for i, score in enumerate(result["scores"]):
            self.assertEqual(sum(g["recovered"][i] for g in groups), common["recovered"][i])
            self.assertEqual(score["recovered"] + score["unresolved"], score["eligible"])
            self.assertEqual(score["falseN"], score["eligible"])
            self.assertLessEqual(score["falseCount"], score["falseN"])
        for group in (groups[0], groups[2]):
            self.assertEqual(group["end"][0], 0)
        observed = torch.tensor(demo["bits"], dtype=torch.bool)[:, None]
        torch.testing.assert_close(wire.follow(observed)[:, 0], torch.tensor(demo["probs"]))
        self.assertNotEqual(demo["old"], demo["new"])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_follow(self):
        bits = wire.trials(31009, "cpu", 32)[3]
        torch.testing.assert_close(wire.follow(bits), wire.follow(bits.cuda()).cpu(),
                                   atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
