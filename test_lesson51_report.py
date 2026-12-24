"""第五十一课。用手算的六局分清四种参照和第三路的生成、采纳次数。"""
import json
import unittest

import torch

from lesson51_report import summary


def sample():
    strict = torch.zeros(6, 2, 7, dtype=torch.bool)
    strict[[0, 1, 3, 5], 0, 0] = strict[[0, 2, 4], 1, 0] = True
    strict[[0, 1, 3, 4], 0, -2] = True
    strict[[0, 1, 2, 4], 0, -1] = strict[[1, 2, 3], 1, -1] = True
    hit = torch.zeros_like(strict)
    hit[[0, 3, 4], 0, -1] = hit[[0, 1, 4], 1, -1] = True
    kind = torch.where(strict, 4, -1)
    kind[3, 0, -1], kind[4, 1, -1] = 3, 0
    choice = torch.zeros(6, 7, dtype=torch.long)
    choice[:, 0] = -1
    choice[[2, 3], -1] = 2
    opens, weak, generated = torch.zeros(3, 6, 7, dtype=torch.bool)
    opens[1:5, 3:] = True
    weak[2:5, -2:] = generated[2:5, -1] = True
    return dict(truth=torch.full((6,), 4), fault=torch.tensor([1, 1, 2, 2, 3, 3]),
                old=torch.tensor([1, 1, 0, 0, 1, 0]).bool(), strict=strict, hit=hit, kind=kind,
                opens=opens, weak=weak, generated=generated, choice=choice)


class Lesson51Report(unittest.TestCase):
    def test_generation_adoption_and_paired_gains(self):
        rows = summary(4, sample())["rows"]
        self.assertEqual(len(rows), 7)
        self.assertTrue(all(r["thirdGain"] == r["thirdLoss"] == 0 for r in rows[:-1]))
        row = rows[-1]
        self.assertEqual((row["opens"], row["weak"], row["generated"], row["third"]), (4, 3, 3, 2))
        self.assertEqual((row["thirdGain"], row["thirdLoss"]), (1, 1))
        self.assertEqual((row["gain45"], row["loss45"]), (1, 0))
        self.assertEqual(row["clean"], dict(n=6, strict=4, hits=3, paused=4, defer=1, gained=2,
                                            lost=2, both=2, retained=4, baseWins=4))

    def test_retention_and_fault_denominators(self):
        row = summary(4, sample())["rows"][-1]
        self.assertEqual(row["shock"], dict(n=6, strict=3, hits=3, paused=3, defer=2, gained=2,
                                            lost=2, both=1, retained=2, baseWins=4))
        keys = ("n", "baseWins", "retained", "strict", "gained", "lost")
        self.assertEqual([tuple(f[k] for k in keys) for f in row["byFault"]],
                         [(2, 2, 1, 1, 1, 1), (2, 1, 1, 2, 1, 0), (2, 1, 0, 0, 0, 1)])
        for key, count in row["shock"].items():
            self.assertEqual(sum(f[key] for f in row["byFault"]), count)

    def test_no_fault_on_legacy_and_audit_round_trip(self):
        data = sample()
        data["fault"].zero_()
        report = summary(4, dict(data, extra=torch.zeros(6)))
        for row in report["rows"]:
            self.assertEqual(row["clean"]["n"], 6)
            for empty in [row["shock"], *row["byFault"]]:
                self.assertFalse(any(empty.values()))
        audit = json.loads(json.dumps(report, allow_nan=False))["audit"]
        self.assertEqual(audit, {k: v.tolist() for k, v in data.items()})
        self.assertEqual(summary(4, {k: torch.tensor(v) for k, v in audit.items()}), report)
