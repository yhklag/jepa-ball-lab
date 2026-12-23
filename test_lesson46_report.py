"""第四十六课。用三局小样本检查重规划、单步贡献和配对得失。"""
import json
import unittest

import torch

from lesson46_report import evaluate, summary


def sample():
    score = torch.zeros(3, 2, 3, 3)
    score[0, 0] = torch.tensor([[.15, 1., .85], [1., 0., .85], [.15, 1., 0.]])
    score[0, 1, 2, 1] = .15
    score[0, 1, 1, 2] = 1.  # 换首推后照搬原后两推会走到这里，实际重规划不会。
    score[1, 1, 0] = torch.tensor([.85, .15, 1.])
    strict = score >= .85
    hit = (score == .15) | (score == 1.)
    kind = torch.where(strict, 4, torch.where(hit, 3, -1))

    c0 = torch.tensor([[0, 1, 1, 1], [1]*4, [1]*4])
    c1 = torch.zeros(3, 2, 4, dtype=torch.long)
    c1[0, 0], c1[0, 1], c1[2, 1] = 1, 2, 2
    c2 = torch.zeros(3, 2, 3, 4, dtype=torch.long)
    c2[0, 0, 1], c2[0, 0, 2], c2[0, 1, 2] = 2, 1, 1
    c2[1, 1, 0] = torch.tensor([1, 0, 2, 2])
    return dict(kind=kind, strict=strict, hit=hit, truth=torch.full((3,), 4),
                same=torch.tensor([[1, 0], [0, 1], [1, 0]]).bool(), c0=c0, c1=c1, c2=c2)


class Lesson46Report(unittest.TestCase):
    def test_replan_after_single_intervention(self):
        rows = evaluate(sample())
        self.assertEqual(len(rows), 4)
        old = rows[0]
        self.assertEqual(old["choice"].tolist(), [[0, 1, 2], [1, 0, 1], [1, 2, 0]])
        self.assertEqual(old["same16"].tolist(), [True, True, False])
        self.assertEqual(old["available"].tolist(), [True, True, False])
        expected = [[[.85, .15], [0., .15], [0., 0.]],
                    [[.15, .85, 1.], [.15, 0., 0.], [0., 0., 0.]],
                    [[1., 0., .85], [.85, .15, 1.], [0., 0., 0.]]]
        for a, want in zip(old["alternatives"], expected, strict=True):
            torch.testing.assert_close(a, torch.tensor(want))
        credit = torch.tensor([[.70, .275, .35], [.15, .15, -.775], [0., 0., 0.]])
        torch.testing.assert_close(old["credit"], credit)
        for r in rows:
            for j, a in enumerate(r["alternatives"]):
                torch.testing.assert_close(a[torch.arange(3), r["choice"][:, j]], r["score"])

    def test_positive_credit_can_still_be_improved(self):
        data = sample()
        g = summary(4, dict(data, unused=torch.ones(3)))
        self.assertEqual(set(g["audit"]), set(data))
        old, new, third, final = g["rows"]
        self.assertEqual((old["correct"], old["wrong"], old["defer"], old["same16"]), (1, 1, 1, 2))
        self.assertEqual((old["available"], old["strictJoint"], old["missed"]), (2, 1, 1))
        self.assertEqual(old["avoidable"], [0, 1, 2])
        self.assertAlmostEqual(old["meanCredit"][1], .425/3)
        self.assertEqual((new["changed"], new["changedByStep"]), (2, [1, 1, 2]))
        self.assertEqual((new["gainedHits"], new["lostHits"], new["gainedStrict"], new["lostStrict"]),
                         (1, 1, 1, 1))
        self.assertEqual((new["lostAvailable"], third["strictHit"], final["changed"]), (1, 1, 2))
        restored = {k: torch.tensor(v) for k, v in json.loads(json.dumps(g, allow_nan=False))["audit"].items()}
        self.assertEqual(summary(4, restored)["rows"], g["rows"])
