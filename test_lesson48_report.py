"""第四十八课。手算四局共同胜、四局共同败和两局原策略结果相反的对照。"""
import json
import unittest

import torch

from lesson48_report import summary


def sample():
    strict = torch.zeros(10, 2, 3, 3, dtype=torch.bool)
    hit = torch.zeros_like(strict)
    c0 = torch.zeros(10, 7, dtype=torch.long)
    c1 = torch.zeros(10, 2, 7, dtype=torch.long)
    c2 = torch.zeros(10, 2, 3, 7, dtype=torch.long)
    # 不同组在同一棵树上走不同路线。各行列出动作和严格通过的局号。
    routes = {
        0: ((0, 0, 0), [0, 1, 2, 3, 8]),
        1: ((1, 1, 1), [0, 1, 2, 3, 9]),
        2: ((1, 0, 0), [2, 3, 4, 5, 9]),
        4: ((0, 1, 1), [0, 3, 5, 7, 9]),
        5: ((0, 1, 0), [0, 1, 2, 3, 4, 5, 9]),
        6: ((1, 1, 0), [0, 1, 3, 4, 6, 7, 9]),
    }
    for policy, ((a, b, c), passed) in routes.items():
        c0[:, policy], c1[:, a, policy], c2[:, a, b, policy] = a, b, c
        strict[passed, a, b, c] = True
    # 整局锁定组只在最后一局选第二套原策略。
    c0[9, 3], c1[9, 1, 3], c2[9, 1, 1, 3] = 1, 1, 1
    hit[[0, 2], 0, 0, 0] = True
    hit[[2, 4, 8], 1, 1, 0] = True
    return dict(kind=torch.where(strict, 4, -1), strict=strict, hit=hit, truth=torch.full((10,), 4),
                same=torch.zeros(10, 2, dtype=torch.bool), c0=c0, c1=c1, c2=c2)


class Lesson48Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_broken_and_rescued_are_paired_by_episode(self):
        rows = summary(4, sample())["rows"]
        keys = ("broken", "rescued", "fixed", "fresh", "kept")
        expected = [(0, 0, 2, 0, 0), (0, 0, 2, 0, 0), (2, 2, 0, 0, 2), (0, 0, 2, 0, 0),
                    (2, 2, 1, 1, 1), (0, 2, 2, 0, 2), (1, 3, 2, 1, 1)]
        self.assertEqual([tuple(row[k] for k in keys) for row in rows], expected)
        for row in rows:
            self.assertEqual((row["bothWon"], row["bothLost"]), (4, 4))
            self.assertEqual(row["broken"], rows[2]["broken"] - row["fixed"] + row["fresh"])

    def test_baseline_pairing_and_replay(self):
        data = sample()
        report = summary(4, dict(data, unused=torch.ones(10)))
        old, _, _, locked, _, _, switched = report["rows"]
        keys = ("changed", "gainedStrict", "lostStrict", "gainedHits", "lostHits")
        self.assertEqual([old[k] for k in keys], [0, 0, 0, 0, 0])
        self.assertEqual([locked[k] for k in keys], [1, 1, 0, 0, 0])
        self.assertEqual([switched[k] for k in keys], [10, 4, 2, 2, 1])
        audit = json.loads(json.dumps(report, allow_nan=False))["audit"]
        self.assertEqual(audit, {k: v.tolist() for k, v in data.items()})
        self.assertEqual(summary(4, {k: torch.tensor(v) for k, v in audit.items()}), report)
