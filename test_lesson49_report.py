"""第四十九课。手算重复动作、实际末推和两个参照组下的得失。"""
import json
import unittest

import torch

from lesson49_report import evaluate, options, summary


def empty_tree(n, groups):
    strict = torch.zeros(n, 2, 3, 3, dtype=torch.bool)
    return dict(strict=strict, hit=torch.zeros_like(strict), kind=torch.full(strict.shape, -1),
                truth=torch.full((n,), 4), same=torch.zeros(n, 2, dtype=torch.bool),
                unique1=torch.ones(n, 2, 3, dtype=torch.bool),
                c0=torch.zeros(n, groups, dtype=torch.long),
                c1=torch.zeros(n, 2, groups, dtype=torch.long),
                c2=torch.zeros(n, 2, 3, groups, dtype=torch.long))


class Lesson49Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_distinct_routes_and_policy_specific_last_push(self):
        data = empty_tree(3, 3)
        strict = data["strict"]
        # 前两局选首推 0 时，第二推的前两项完全重复。
        data["unique1"][:2, 0, 1] = False
        strict[0, 0, :2, 1] = strict[0, 0, 2, 0] = True
        strict[1, 0, :2, 0] = True
        strict[0, 1, :2, 0] = strict[0, 1, 2, 1] = True
        strict[2, 0] = strict[0, 1]
        strict[2, 1, :, 1] = True  # 三条都可行，实际末推全部选错。
        data["kind"][strict] = 4
        data["c2"][0, 0, :, 1] = 1
        data["c2"][0, 0, :2, 2] = 1
        data["c0"][1, 2] = 1

        viable, robust = options(data)
        torch.testing.assert_close(viable, torch.tensor([[2, 3], [1, 0], [3, 3]]))
        torch.testing.assert_close(robust, torch.tensor([[2, 2], [1, 0], [2, 0]]))
        rows = summary(4, data)["rows"]
        self.assertEqual([(r["firstAvailable"], r["multiple"], r["robust"]) for r in rows],
                         [(3, 2, 1), (3, 2, 1), (2, 2, 2)])

    def test_pairing_first_difference_and_audit(self):
        data = empty_tree(6, 4)
        # 旧组 000 赢 0、1、2、3 局。上一组 111 赢 2、3、4 局。
        data["strict"][:4, 0, 0, 0] = data["strict"][2:5, 1, 1, 1] = True
        data["c0"][:, 1] = data["c1"][:, 1, 1] = data["c2"][:, 1, 1, 1] = 1
        # 最后一组赢 0、4、5 局。相对旧组少赢的三局，首次分歧各落一推。
        data["strict"][0, 1, 0, 0] = data["strict"][5, 0, 0, 1] = True
        data["kind"][data["strict"]] = 4
        data["hit"][0, 1, 0, 0] = data["hit"][1, 1, 1, 1] = data["hit"][5, 0, 0, 1] = True
        for j, (a, b, c) in enumerate([(1, 0, 0), (1, 1, 1), (0, 1, 1), (0, 0, 1), (1, 1, 1), (0, 0, 1)]):
            data["c0"][j, 3], data["c1"][j, a, 3], data["c2"][j, a, b, 3] = a, b, c
        self.assertEqual(evaluate(data)[3]["strict"].tolist(), [True, False, False, False, True, True])
        report = summary(4, dict(data, unused=torch.ones(6)))
        old, prior, _, last = report["rows"]
        self.assertEqual((old["lostStrict"], old["lostHits"], old["changed"]), (0, 0, 0))
        self.assertEqual(prior["lossAt"], [2, 0, 0])
        self.assertEqual(last["lossAt"], [1, 1, 1])
        self.assertEqual((last["gainedVsPrevious"], last["lostVsPrevious"]), (2, 2))
        self.assertEqual((last["repaired"], last["fresh"], last["both"]), (1, 2, 2))
        for row in report["rows"]:
            self.assertEqual(sum(row["lossAt"]), row["lostStrict"])
            self.assertEqual(row["lostStrict"], prior["lostStrict"] - row["repaired"] + row["fresh"])
        audit = json.loads(json.dumps(report, allow_nan=False))["audit"]
        self.assertEqual(audit, {k: v.tolist() for k, v in data.items()})
        self.assertEqual(summary(4, {k: torch.tensor(v) for k, v in audit.items()}), report)
