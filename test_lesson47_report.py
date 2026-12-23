"""第四十七课。用六局手工结果分开核对严过、进球、首次改道与后续重规划。"""
import json
import unittest

import torch

from lesson47_report import evaluate, summary


def sample():
    strict = torch.zeros(6, 2, 3, 3, dtype=torch.bool)
    hit = torch.zeros_like(strict)
    c0 = torch.zeros(6, 6, dtype=torch.long)
    c1 = torch.zeros(6, 2, 6, dtype=torch.long)
    c2 = torch.zeros(6, 2, 3, 6, dtype=torch.long)

    # 旧策略全选 000，前三局严过。直接改道损失第 0、1 局，新增第 3、4 局。
    strict[:3, 0, 0, 0] = True
    hit[1:3, 0, 0, 0] = True
    direct = [(1, 1, 1), (0, 2, 2), (0, 0, 0), (1, 1, 1), (0, 0, 1), (0, 0, 0)]
    # 保护组救回第 0 局，另失第 2 局。保住第 3 局，新增第 5 局。
    guarded = [(1, 2, 2), (0, 2, 2), (0, 0, 2), (1, 1, 1), (0, 0, 0), (0, 0, 1)]
    for policy, routes in ((1, direct), (5, guarded)):
        for j, (a, b, c) in enumerate(routes):
            c0[j, policy], c1[j, a, policy], c2[j, a, b, policy] = a, b, c
    strict[0, 1, 2, 2] = strict[3, 1, 1, 1] = strict[4:, 0, 0, 1] = True
    hit[0, 1, 1, 1] = hit[2, 0, 0, 2] = hit[3, 1, 1, 1] = True

    # 保护组第 0 局换首推后会选 012（只进球），照搬后两推则是 022（双赢）。
    c1[0, 0, 5], c2[0, 0, 1, 5] = 1, 2
    hit[0, 0, 1, 2] = hit[0, 1, 1, 0] = True
    strict[0, 0, 2, 2] = hit[0, 0, 2, 2] = True
    strict[0, 1, 2, 0] = hit[0, 1, 2, 0] = True
    return dict(kind=torch.where(strict, 4, -1), strict=strict, hit=hit, truth=torch.full((6,), 4),
                same=torch.zeros(6, 2, dtype=torch.bool), c0=c0, c1=c1, c2=c2)


class Lesson47Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_saved_old_wins_and_lost_new_wins(self):
        rows = summary(4, sample())["rows"]
        self.assertEqual(len(rows), 6)
        old, direct, *_, guarded = rows
        self.assertEqual((old["changed"], old["saved"], old["lostStrict"]), (0, 2, 0))
        self.assertEqual((direct["saved"], direct["newLoss"], direct["keptGain"]), (0, 0, 2))
        self.assertEqual((guarded["saved"], guarded["newLoss"], guarded["keptGain"]), (1, 1, 1))
        self.assertEqual((guarded["gainedStrict"], guarded["lostStrict"]), (2, 2))
        self.assertEqual((guarded["gainedHits"], guarded["lostHits"]), (1, 1))
        for row in rows:
            self.assertEqual(row["lostStrict"], direct["lostStrict"] - row["saved"] + row["newLoss"])
            self.assertEqual(sum(row["firstDiff"]), row["changed"])
            self.assertEqual(sum(row["lossAt"]), row["lostStrict"])

    def test_only_first_difference_counts(self):
        data = sample()
        report = summary(4, dict(data, unused=torch.ones(6)))
        direct, guarded = report["rows"][1], report["rows"][5]
        self.assertEqual(direct["lossAt"], [1, 1, 0])
        self.assertEqual(guarded["changedByStep"], [2, 3, 5])
        self.assertEqual(guarded["firstDiff"], [2, 1, 2])
        self.assertEqual(guarded["lossAt"], [0, 1, 1])
        audit = json.loads(json.dumps(report, allow_nan=False))["audit"]
        self.assertEqual(audit, {k: v.tolist() for k, v in data.items()})
        self.assertEqual(summary(4, {k: torch.tensor(v) for k, v in audit.items()}), report)

    def test_credit_follows_replanned_actions(self):
        guarded = evaluate(sample())[5]
        self.assertEqual(guarded["choice"][0].tolist(), [1, 2, 2])
        expected = [[.15, .85], [0., .15, .85], [1., 0., .85]]
        for a, want in zip(guarded["alternatives"], expected, strict=True):
            torch.testing.assert_close(a[0], torch.tensor(want))
        torch.testing.assert_close(guarded["credit"][0], torch.tensor([.70, .775, .35]))
