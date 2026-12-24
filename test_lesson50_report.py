"""第五十课。手算六局的故障前选择、分支末推和正常胜局保留数。"""
import json
import unittest

import torch

from lesson50_report import evaluate, summary


def sample():
    # 基线每局都走 00。第二组前五局改第二推，正常时末推选 2，受扰时改选 1。
    mid = torch.zeros(6, 2, dtype=torch.long)
    mid[:5, 1] = 1
    tail = torch.zeros(6, 2, 3, 2, dtype=torch.long)
    tail[:, 0, :, 1], tail[:, 1, :, 1] = 2, 1
    strict = torch.zeros(6, 2, 3, 3, dtype=torch.bool)
    strict[[0, 1, 3, 5], 0, 0, 0] = strict[[0, 2, 4], 1, 0, 0] = True
    strict[[0, 1, 2, 4], 0, 1, 2] = strict[[1, 2, 3], 1, 1, 1] = True
    # 有可通过的末推，但没有选中。
    strict[3, 0, 1, 0] = strict[0, 1, 1, 2] = strict[5, 1, 0, 2] = True
    hit = torch.zeros_like(strict)
    hit[[0, 3, 4], 0, 1, 2] = hit[[0, 1, 4], 1, 1, 1] = True
    kind = torch.where(strict, 4, -1)
    kind[3, 0, 1, 2], kind[4, 1, 1, 1] = 3, 0
    return dict(truth=torch.full((6,), 4), fault=torch.tensor([1, 1, 2, 2, 3, 3]),
                first=torch.tensor([0, 0, 1, 1, 0, 1]), old=torch.tensor([1, 1, 0, 0, 1, 0]).bool(),
                strict=strict, hit=hit, kind=kind, mid=mid, tail=tail,
                owner=torch.tensor([[0, 1], [1, 1], [0, 0], [1, 0], [0, 0], [1, 1]]))


class Lesson50Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_same_mid_with_replanned_tail(self):
        _, result = evaluate(sample())
        self.assertEqual(result["mid"].tolist(), [1, 1, 1, 1, 1, 0])
        self.assertEqual(result["tail"].tolist(), [[2, 1]]*6)
        self.assertEqual(result["strict"].int().tolist(), [[1, 0], [1, 1], [1, 1], [0, 1], [1, 0], [0, 0]])
        self.assertEqual(result["available"].int().tolist(), [[1, 1]]*4 + [[1, 0], [1, 1]])
        self.assertEqual(result["kind"][4].tolist(), [4, 0])
        self.assertEqual(result["hit"][4].tolist(), [True, True])

    def test_retention_and_reference_gains_use_different_pairs(self):
        base, row = summary(4, sample())["rows"]
        self.assertEqual((base["loss45"], base["gain45"], base["swaps"], base["changes"]), (1, 2, 0, 0))
        self.assertEqual((row["loss45"], row["gain45"], row["swaps"], row["changes"]), (0, 1, 2, 5))
        self.assertEqual(row["clean"], dict(n=6, strict=4, hits=3, paused=4, defer=1, available=6,
                                            gained=2, lost=2, both=2, retained=4, baseWins=4))
        self.assertEqual(row["shock"], dict(n=6, strict=3, hits=3, paused=3, defer=2, available=5,
                                            gained=2, lost=2, both=1, retained=2, baseWins=4))
        keys = ("n", "baseWins", "retained", "strict", "gained", "lost")
        self.assertEqual([tuple(f[k] for k in keys) for f in row["byFault"]],
                         [(2, 2, 1, 1, 1, 1), (2, 1, 1, 2, 1, 0), (2, 1, 0, 0, 0, 1)])
        for k, count in row["shock"].items():
            self.assertEqual(sum(f[k] for f in row["byFault"]), count)

    def test_missing_fault_and_audit_round_trip(self):
        data = sample()
        data["fault"].fill_(2)
        report = summary(4, dict(data, extra=torch.zeros(6)))
        for row in report["rows"]:
            one, two, three = row["byFault"]
            self.assertEqual(two, row["shock"])
            self.assertEqual(one, three)
            self.assertFalse(any(one.values()))
        audit = json.loads(json.dumps(report, allow_nan=False))["audit"]
        self.assertEqual(audit, {k: v.tolist() for k, v in data.items()})
        self.assertEqual(summary(4, {k: torch.tensor(v) for k, v in audit.items()}), report)
