"""第四十五课。用可手算的三路线结果检验选路与末推两个阶段。"""
import json
import unittest

import torch

from lesson45_report import summary


def example():
    # 每行三列对应同一局的三种第二推。第二局首选虽有过关机会，末推却未兑现。
    passed = torch.tensor([[1, 0, 0], [0, 1, 1], [0, 0, 0], [0, 1, 0], [1, 1, 1]]).bool()
    hit = torch.tensor([[0, 1, 0], [1, 1, 0], [0, 1, 1], [1, 0, 0], [1, 1, 1]]).bool()
    kind = torch.tensor([[4, 2, 3], [-1, 4, 4], [2, -1, 3], [0, 4, 2], [4, 4, 4]])
    count = torch.tensor([[1, 0, 0], [1, 2, 1], [0, 1, 0], [0, 1, 0], [3, 2, 3]])
    reward = .85*passed+.15*hit
    actual = reward.amax(1, keepdim=True)-reward
    y = dict(truth=torch.full_like(kind, 4), kind=kind, strict=passed, hit=hit, reward=reward,
             regret=actual, count=count, available=count > 0, last=torch.zeros_like(kind),
             lateRegret=.85*((count > 0) & ~passed))
    zero = torch.zeros_like(actual)
    old = dict(choice=torch.zeros(5, dtype=torch.long), risk=zero, evidence=zero, hit=zero, options=zero)
    new = dict(old, choice=torch.tensor([1, 1, 1, 1, 2]))
    risk = torch.tensor([[0., 1., 1.], [1., 0., 0.], [0., 0., 0.], [1., 0., 1.], [0., 0., 0.]])
    return summary(4, y, [old, new, new, dict(new, risk=risk)])


class Lesson45Report(unittest.TestCase):
    def test_early_regret_and_late_miss(self):
        old, new, _, final = example()["rows"]
        self.assertEqual((old["available"], old["strictJoint"], old["missed"]), (3, 2, 1))
        self.assertEqual((old["correct"], old["wrong"], old["defer"]), (2, 2, 1))
        self.assertEqual((new["hits"], new["strictHit"], new["paused"]), (4, 2, 3))
        self.assertEqual(new["choiceCounts"], [0, 4, 1])
        self.assertEqual(new["optionCounts"], [1, 2, 1, 1])
        # 门槛等于 0.70 时也算重后悔。Brier 分母是 15 条路线，不限于选中的 5 条。
        self.assertEqual((old["severe"], new["severe"]), (2, 1))
        self.assertAlmostEqual(old["meanRegret"], .34)
        self.assertAlmostEqual(new["meanRegret"], .14)
        self.assertAlmostEqual(new["riskBrier"], 5/15)
        self.assertEqual(final["riskBrier"], 0)

    def test_paired_changes_and_review(self):
        g = example()
        new = g["rows"][1]
        self.assertEqual(new["changed"], 5)
        for key in ("Hits", "Strict", "Available"):
            self.assertEqual((new["gained"+key], new["lost"+key]), (2, 1))
        self.assertEqual((new["addedSevere"], new["avoidedSevere"]), (1, 2))
        audit = json.loads(json.dumps(g, allow_nan=False))["audit"]
        self.assertEqual(len(audit["predictions"]["risk"]), 2)
        for row, choices in zip(g["rows"], audit["choice"], strict=True):
            self.assertEqual(sum(audit["strict"][j][c] for j, c in enumerate(choices)), row["strictJoint"])
